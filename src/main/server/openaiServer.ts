import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import { EventEmitter } from 'node:events'
import { Readable } from 'node:stream'
import type { InstalledModel, LocalServerState, Settings } from '@shared/types'
import { bearerMatches, hostHeaderAllowed, hostnameOf, isLoopback } from './hostGuard'
import { settings } from '../store/settings'
import { models } from '../models/registry'
import { engine } from '../engine/manager'
import { estimateTokens } from '@core/engine/context'
import { embedder } from '../rag/embedder'
import { codeOf, StatusError, statusOf } from '@core/errors'
import { setOwnServerPort } from './state'
import { chatParamsFrom, corsAllowHeaders, embeddingInputs, embeddingToBase64, wantsStreamUsage } from './params'

export type ServerState = LocalServerState

/** One POST should not be able to take the process down with it. */
const MAX_BODY_BYTES = 8 * 1024 * 1024

/** An error that already knows which status it deserves. */
class HttpError extends StatusError {}

/**
 * An OpenAI-compatible endpoint so other tools on the machine can use the model
 * Rorbu has loaded — the same trick LM Studio's local server pulls.
 */
class LocalServer extends EventEmitter {
  private server: Server | null = null
  /** The settings the running server goes by; null while it is off. */
  private live: Settings['server'] | null = null
  /** Set when a change of settings, not the user, is why the server is off. */
  private refused = false
  /** Starts and stops one after the other: two changes in a row must not race. */
  private queue: Promise<unknown> = Promise.resolve()
  private _state: ServerState = {
    running: false,
    host: '127.0.0.1',
    port: 1234,
    url: null,
    error: null,
    requests: 0,
    startedAt: null
  }

  get state(): ServerState {
    return this._state
  }

  private patch(patch: Partial<ServerState>): void {
    this._state = { ...this._state, ...patch }
    this.emit('changed', this._state)
  }

  private log(line: string): void {
    if (settings.get().server.logRequests) this.emit('log', `${new Date().toLocaleTimeString()} ${line}`)
  }

  start(): Promise<ServerState> {
    return this.inTurn(() => this.open())
  }

  stop(): Promise<ServerState> {
    this.refused = false
    return this.inTurn(() => this.close())
  }

  private inTurn(step: () => Promise<ServerState>): Promise<ServerState> {
    const run = this.queue.then(step)
    this.queue = run.catch(() => undefined)
    return run
  }

  /**
   * Follows a change of settings while the server runs.
   *
   * The key used to be read on every request but checked for only at the start:
   * emptying the field on a server that listens on the network opened it to
   * everyone there. And a new address or port was shown but never taken up, so
   * "this machine only" went on listening on the network. A change now restarts
   * the server, and what `open` would refuse stops it, with the reason shown.
   */
  applySettings(): Promise<void> {
    return this.inTurn(async () => {
      const cfg = settings.get().server
      const before = this.live
      const running = before !== null
      if (!running && !(this.refused && cfg.enabled)) return this._state
      if (before && before.host === cfg.host && before.port === cfg.port && before.apiKey === cfg.apiKey) {
        this.live = { ...cfg }
        return this._state
      }
      try {
        await this.open()
        this.refused = false
      } catch (err) {
        this.refused = true
        this.log(`stopped: ${(err as Error).message}`)
      }
      return this._state
    }).then(() => undefined)
  }

  private async open(): Promise<ServerState> {
    await this.close()
    const cfg = { ...settings.get().server }

    // Binding past loopback puts the loaded model on the network. Without a key
    // anything that can route here could use it, so refuse rather than surprise.
    if (!isLoopback(cfg.host) && !cfg.apiKey.trim()) {
      const message =
        `Refusing to listen on ${cfg.host} without an API key — anything on your network could use the loaded model. ` +
        'Set a key in Settings → Local server, or bind to 127.0.0.1.'
      this.patch({ running: false, error: message, url: null })
      throw new Error(message)
    }

    const server = createServer((req, res) => void this.handle(req, res))
    this.server = server

    await new Promise<void>((resolve, reject) => {
      server.once('error', (err: NodeJS.ErrnoException) => {
        const message =
          err.code === 'EADDRINUSE'
            ? `Port ${cfg.port} is already in use — pick another one.`
            : err.message
        this.patch({ running: false, error: message, url: null })
        reject(new Error(message))
      })
      server.listen(cfg.port, cfg.host, () => resolve())
    })

    // What the OS actually gave us, which differs from the setting when that is 0.
    const address = server.address()
    const port = typeof address === 'object' && address ? address.port : cfg.port
    setOwnServerPort(port)
    this.live = cfg
    this.patch({
      running: true,
      host: cfg.host,
      port,
      url: `http://${cfg.host}:${port}`,
      error: null,
      requests: 0,
      startedAt: Date.now()
    })
    this.log(`listening on http://${cfg.host}:${port}`)
    return this._state
  }

  private async close(): Promise<ServerState> {
    const server = this.server
    this.server = null
    this.live = null
    if (server) {
      // close() waits for open connections to end, and a streaming completion
      // never ends on its own — the app would sit there on quit waiting for it.
      server.closeAllConnections()
      await new Promise<void>((resolve) => server.close(() => resolve()))
      this.log('stopped')
    }
    setOwnServerPort(null)
    this.patch({ running: false, url: null, startedAt: null })
    return this._state
  }

  private cors(req: IncomingMessage, res: ServerResponse): void {
    if (!this.live?.cors) return
    res.setHeader('Access-Control-Allow-Origin', '*')
    res.setHeader('Access-Control-Allow-Headers', corsAllowHeaders(req.headers['access-control-request-headers']))
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
    res.setHeader('Access-Control-Max-Age', '600')
  }

  private unauthorized(req: IncomingMessage): boolean {
    return !bearerMatches(req.headers.authorization, this.live?.apiKey ?? '')
  }

  private async body(req: IncomingMessage): Promise<Record<string, unknown>> {
    const chunks: Buffer[] = []
    let size = 0
    for await (const c of req) {
      const buf = c as Buffer
      size += buf.length
      if (size > MAX_BODY_BYTES) {
        req.destroy()
        throw new HttpError(413, `Request body is larger than ${Math.round(MAX_BODY_BYTES / (1024 * 1024))} MB`)
      }
      chunks.push(buf)
    }
    if (!chunks.length) return {}
    let parsed: unknown
    try {
      parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'))
    } catch {
      // Answering malformed JSON as if it were an empty body told the client
      // "messages is required" about a request that had messages in it.
      throw new HttpError(400, 'The request body is not valid JSON')
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new HttpError(400, 'The request body must be a JSON object')
    }
    return parsed as Record<string, unknown>
  }

  private json(res: ServerResponse, status: number, payload: unknown): void {
    res.writeHead(status, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(payload))
  }

  /** An error as OpenAI shapes one, with the status it deserves. */
  private fail(res: ServerResponse, err: unknown): void {
    const status = statusOf(err)
    const code = codeOf(err)
    this.json(res, status, {
      error: {
        message: (err as Error).message,
        type: status >= 500 ? 'server_error' : 'invalid_request_error',
        ...(code ? { code } : {})
      }
    })
  }

  private modelEntry(m: InstalledModel): Record<string, unknown> {
    return {
      id: m.id,
      object: 'model',
      created: Math.floor(m.addedAt / 1000),
      owned_by: m.repo || 'local',
      rorbu: { name: m.name, quant: m.quant, params: m.params, context: m.maxContextLength }
    }
  }

  /** An installed model by id or by display name; null lets the engine pick. */
  private resolveModel(requested: unknown): string | null {
    if (typeof requested !== 'string' || !requested) return null
    if (models.get(requested)) return requested
    return models.list().find((m) => m.name === requested)?.id ?? null
  }

  private async handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const cfg = this.live
    if (!cfg) {
      res.destroy()
      return
    }
    this.cors(req, res)

    if (!hostHeaderAllowed(cfg.host, req.headers.host)) {
      const claimed = hostnameOf(req.headers.host)
      this.log(`refused request addressed to ${claimed}`)
      this.json(res, 403, {
        error: {
          message: `This server only answers to 127.0.0.1, not to ${claimed}.`,
          type: 'invalid_request_error'
        }
      })
      return
    }

    // A page in the user's browser can reach 127.0.0.1 as easily as a local
    // tool can. A request carrying an Origin is a browser making a cross-origin
    // call, and only counts when CORS was deliberately switched on for it.
    if (req.headers.origin && !cfg.cors) {
      this.log(`refused cross-origin request from ${req.headers.origin}`)
      this.json(res, 403, {
        error: {
          message: 'Cross-origin requests are off. Turn CORS on in Settings → Local server if you meant this.',
          type: 'invalid_request_error'
        }
      })
      return
    }

    if (req.method === 'OPTIONS') {
      res.writeHead(204)
      res.end()
      return
    }

    // Only the path and query are used, so the base is fixed. Built from the
    // Host header, a value the guard lets through — `127.0.0.1:abc` — made
    // `new URL` throw before any response: the socket stayed open and the
    // main process logged an unhandled rejection.
    let url: URL
    try {
      url = new URL(req.url ?? '/', 'http://localhost')
    } catch {
      this.json(res, 400, { error: { message: 'Malformed request URL', type: 'invalid_request_error' } })
      return
    }
    this.patch({ requests: this._state.requests + 1 })
    this.log(`${req.method} ${url.pathname}`)

    const authorized = !this.unauthorized(req)

    // Health checks — a supervisor, an IDE plugin deciding whether to offer the
    // server — send no key, and LM Studio and Ollama answer them openly. Behind
    // the key every one of them saw a 401 and reported the server as down.
    // Which model is loaded stays the key holder's business.
    if (url.pathname === '/health' || url.pathname === '/v1/health') {
      const loaded = engine.state.status === 'ready' || engine.state.status === 'generating'
      this.json(res, 200, authorized ? { status: 'ok', model: engine.state.modelName, loaded } : { status: 'ok', loaded })
      return
    }

    if (!authorized) {
      this.json(res, 401, { error: { message: 'Invalid API key', type: 'invalid_request_error', code: 'invalid_api_key' } })
      return
    }

    try {
      // Clients disagree on whether the base URL ends in /v1; answer both.
      const path = url.pathname.replace(/^\/v1(?=\/)/, '')

      if (path === '/models' && req.method === 'GET') {
        this.json(res, 200, { object: 'list', data: models.list().map((m) => this.modelEntry(m)) })
        return
      }

      if (path.startsWith('/models/') && req.method === 'GET') {
        let id: string
        try {
          id = decodeURIComponent(path.slice('/models/'.length))
        } catch {
          throw new HttpError(400, 'Malformed model id')
        }
        const model = models.get(id) ?? models.list().find((m) => m.name === id)
        if (!model) throw new HttpError(404, `The model '${id}' does not exist`, 'model_not_found')
        this.json(res, 200, this.modelEntry(model))
        return
      }

      if (path === '/chat/completions' && req.method === 'POST') {
        await this.chatCompletions(req, res)
        return
      }

      if (path === '/completions' && req.method === 'POST') {
        await this.completions(req, res)
        return
      }

      if (path === '/embeddings' && req.method === 'POST') {
        await this.embeddings(req, res)
        return
      }

      this.json(res, 404, { error: { message: `Unknown route ${url.pathname}`, type: 'invalid_request_error' } })
    } catch (err) {
      // Once a stream has started the status line is long gone, and the stream
      // has already reported its own failure.
      if (res.headersSent) {
        res.end()
        return
      }
      this.fail(res, err)
    }
  }

  /**
   * Aborts when the caller hangs up — an aborted curl, a closed tab. Without
   * it the runtime went on generating to `max_tokens` into a socket nobody was
   * reading, with the GPU held and `engine.generating` never coming back down,
   * which also blocked the idle unload.
   *
   * Only the response's `close` counts. The request's own `close` fires once
   * its body has been read — before any of this runs — so listening for it
   * did nothing at all.
   */
  private hangupSignal(res: ServerResponse): AbortSignal {
    const hangup = new AbortController()
    res.on('close', () => hangup.abort())
    return hangup.signal
  }

  private async chatCompletions(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const payload = await this.body(req)
    const params = chatParamsFrom(payload, settings.get().inference)
    const modelId = this.resolveModel(payload.model)

    const stream = payload.stream === true
    const id = `chatcmpl-${Date.now().toString(36)}`
    const created = Math.floor(Date.now() / 1000)
    const hangup = this.hangupSignal(res)

    if (!stream) {
      const result = await engine.completeOnce({ ...params, modelId, signal: hangup })
      this.json(res, 200, {
        id,
        object: 'chat.completion',
        created,
        model: engine.state.modelId ?? 'local',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: result.content,
              ...(result.reasoning ? { reasoning_content: result.reasoning } : {}),
              ...(result.toolCalls.length ? { tool_calls: result.toolCalls } : {})
            },
            finish_reason: result.finishReason
          }
        ],
        usage: {
          prompt_tokens: result.promptTokens,
          completion_tokens: result.completionTokens,
          total_tokens: result.promptTokens + result.completionTokens
        }
      })
      return
    }

    // The status line waits until the runtime has accepted the request. It
    // used to go out first, so no model installed, a load that failed or a
    // prompt the runtime refused all reached the client as HTTP 200 with the
    // error tucked into the stream — which the SDKs read as an empty answer.
    let opened = false
    const open = (): void => {
      if (opened) return
      opened = true
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive'
      })
    }
    const send = (data: unknown): void => {
      open()
      res.write(`data: ${JSON.stringify(data)}\n\n`)
    }
    const chunk = (delta: Record<string, unknown>, finishReason: string | null = null): Record<string, unknown> => ({
      id,
      object: 'chat.completion.chunk',
      created,
      model: engine.state.modelId ?? 'local',
      choices: [{ index: 0, delta, finish_reason: finishReason }]
    })

    let usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number } | null = null
    try {
      for await (const event of engine.chat({ ...params, modelId, signal: hangup, onOpen: open })) {
        if (event.type === 'content') {
          send(chunk({ content: event.delta }))
        } else if (event.type === 'reasoning') {
          // Thinking used to be dropped here, so a client watching a reasoning
          // model saw nothing for minutes. llama.cpp's own field name is the
          // one the clients that show thinking read.
          send(chunk({ reasoning_content: event.delta }))
        } else if (event.type === 'toolCalls') {
          // OpenAI's stream format numbers every call; the SDKs assemble
          // them by that index and fail on a delta without one.
          send(chunk({ tool_calls: event.calls.map((c, index) => ({ index, ...c })) }))
        } else if (event.type === 'usage') {
          usage = {
            prompt_tokens: event.promptTokens,
            completion_tokens: event.completionTokens,
            total_tokens: event.promptTokens + event.completionTokens
          }
        } else if (event.type === 'done') {
          send(chunk({}, event.finishReason))
        }
      }
    } catch (err) {
      // A hang-up is not a failure worth writing down, and by then there is
      // nobody left to write it to.
      if (hangup.aborted) return
      if (!opened) {
        this.fail(res, err)
        return
      }
      send({ error: { message: (err as Error).message, type: 'server_error' } })
    }
    if (hangup.aborted) return
    // OpenAI sends usage as one last chunk with no choices, and only to a
    // client that asked for it — others index `choices[0]` on every chunk.
    if (usage && wantsStreamUsage(payload)) {
      send({ id, object: 'chat.completion.chunk', created, model: engine.state.modelId ?? 'local', choices: [], usage })
    }
    open()
    res.write('data: [DONE]\n\n')
    res.end()
  }

  /**
   * The legacy text-completion route, handed to the runtime as it is.
   * llama-server, Ollama and LM Studio all implement it and Rorbu has nothing
   * to add to a raw prompt, so it gets the key check and the model name and
   * goes through untouched, streaming or not.
   */
  private async completions(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const payload = await this.body(req)
    if (payload.prompt === undefined) throw new HttpError(400, 'prompt is required')
    const hangup = this.hangupSignal(res)
    const { res: upstream, release } = await engine.forward('/v1/completions', payload, {
      modelId: this.resolveModel(payload.model),
      signal: hangup
    })
    try {
      const type = upstream.headers.get('content-type') ?? 'application/json'
      res.writeHead(upstream.status, {
        'Content-Type': type,
        ...(type.includes('event-stream') ? { 'Cache-Control': 'no-cache' } : {})
      })
      if (upstream.body) {
        for await (const piece of Readable.fromWeb(upstream.body as never)) {
          if (hangup.aborted) break
          res.write(piece as Buffer)
        }
      }
      res.end()
    } catch (err) {
      if (!hangup.aborted) throw err
    } finally {
      release()
    }
  }

  /**
   * Embeddings, from the runtime file search already uses. The chat runtime
   * is started without `--embeddings` and refuses the route; the embedding
   * runtime exists for exactly this.
   */
  private async embeddings(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const payload = await this.body(req)
    const inputs = embeddingInputs(payload.input)
    const available = embedder.available()
    if (!available) {
      throw new StatusError(503, 'No embedding model is installed. Download one from the Models tab.', 'no_model')
    }
    // Asking for one installed embedding model and getting vectors from another
    // would be silently wrong: the two spaces do not compare. A name Rorbu has
    // never heard of — an SDK default like text-embedding-3-small — means
    // "whatever you have".
    const asked = this.resolveModel(payload.model)
    if (asked && asked !== available.id && models.get(asked)?.capabilities.includes('embedding')) {
      throw new HttpError(400, `Only ${available.name} is served for embeddings. Pick another one under Settings → Retrieval.`)
    }
    const flat = await embedder.embedAll(inputs)
    const dims = flat.length / inputs.length
    const base64 = payload.encoding_format === 'base64'
    const promptTokens = inputs.reduce((n, text) => n + estimateTokens(text), 0)
    this.json(res, 200, {
      object: 'list',
      model: available.id,
      data: inputs.map((_, index) => {
        const vector = flat.subarray(index * dims, (index + 1) * dims)
        return { object: 'embedding', index, embedding: base64 ? embeddingToBase64(vector) : Array.from(vector) }
      }),
      usage: { prompt_tokens: promptTokens, total_tokens: promptTokens }
    })
  }
}

export const localServer = new LocalServer()

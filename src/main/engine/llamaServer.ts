import { execFile, spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { EventEmitter } from 'node:events'
import { dirname, isAbsolute, relative, resolve as resolvePath } from 'node:path'
import { platform } from 'node:process'
import { promisify } from 'node:util'
import type { Backend, InstalledModel } from '@shared/types'
import { settings } from '../store/settings'
import { runtimes } from './runtimes'
import { hardwareSnapshot, invalidateHardwareCache } from '../hardware'
import { readGgufMeta } from '../models/gguf'
import { fitInputFromGguf, gpuLayersFor } from '@core/models/fit'
import { FIT_BUILD, listsDevice, pickDevice, serverArgs, type ServerMode } from './serverArgs'
import { logFile, type LogFile } from '../logger'
import { forgetPid, notePid } from './serverPids'
import { keepAwake } from '../power'

const run = promisify(execFile)

export type { ServerMode }

export interface LaunchResult {
  endpoint: string
  /** The backend that is actually computing — see `observedBackend`. */
  backend: Backend
  contextLength: number
  pid: number
  /** What llama-server reported putting on the GPU, when it said. */
  offload: Offload | null
  /** Something the person should hear about, e.g. a GPU backend that did not come up. */
  warning?: string
}

export interface Offload {
  layers: number
  total: number
}

/**
 * The `offloaded N/M layers to GPU` line llama.cpp prints while loading
 * (`load_tensors:` now, `llm_load_tensors:` in older builds). The last one wins:
 * a log can hold an earlier run's.
 */
export function parseOffload(text: string): Offload | null {
  let found: Offload | null = null
  for (const m of text.matchAll(/offloaded (\d+)\/(\d+) layers to GPU/g)) {
    found = { layers: Number(m[1]), total: Number(m[2]) }
  }
  return found
}

/**
 * Which backend is really doing the work.
 *
 * Release builds of llama.cpp load their GPU backend as a plugin and skip one
 * that will not load — a missing cudart, ROCm not installed — without a log
 * line. The runtime still starts, the UI said "CUDA", and every token came off
 * the CPU. Zero layers in the offload line means the CPU, unless zero is what was
 * asked for.
 *
 * No line used to mean the same, but builds since about b9300 keep it out of the
 * log at the normal verbosity, and every GPU user was told "CPU only". So without
 * the line the runtime's `--list-devices` decides: a backend that did not load has
 * no device there. Null, when it could not be asked, is no reason for an alarm.
 */
export function observedBackend(
  backend: Backend,
  args: string[],
  offload: Offload | null,
  deviceListed: boolean | null = null
): { backend: Backend; warning?: string } {
  if (backend === 'cpu') return { backend }
  const ngl = args.indexOf('-ngl')
  if (ngl !== -1 && args[ngl + 1] === '0') return { backend: 'cpu' }
  if (offload ? offload.layers > 0 : deviceListed !== false) return { backend }
  const label = { cuda: 'CUDA', metal: 'Metal', vulkan: 'Vulkan', rocm: 'ROCm', cpu: 'CPU' }[backend]
  return {
    backend: 'cpu',
    warning:
      `The ${label} runtime started, but no layers went onto the GPU — the model is running on the CPU. ` +
      'The GPU driver or its libraries may be missing; llama-server.log in the logs folder has the details.'
  }
}

function askOsForPort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer()
    srv.once('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      srv.close(() => resolve(port))
    })
  })
}

/**
 * A free port, with the usual gap between letting go of it and llama-server
 * taking it. Nothing closes that window, but losing the race twice in a row is
 * rare enough that a retry turns "model failed to load, no reason given" into
 * a hiccup.
 */
async function freePort(attempts = 3): Promise<number> {
  let last: Error | null = null
  for (let i = 0; i < attempts; i++) {
    try {
      return await askOsForPort()
    } catch (err) {
      last = err as Error
    }
  }
  throw last ?? new Error('Could not find a free port for the model runtime')
}

/** What the runtime's own `--list-devices` prints; null when the build cannot list them. */
async function listDevices(bin: string, env: NodeJS.ProcessEnv): Promise<string | null> {
  try {
    const { stdout, stderr } = await run(bin, ['--list-devices'], { env, timeout: 15_000, killSignal: 'SIGKILL', windowsHide: true })
    return `${stdout}\n${stderr}`
  } catch {
    return null
  }
}

/**
 * The device to run on when there are several GPUs, from the runtime's own
 * `--list-devices`. Null when the build cannot list them (it then gets
 * `--split-mode none --main-gpu`), or when the pick matches nothing.
 */
async function deviceFor(bin: string, env: NodeJS.ProcessEnv, gpuNames: string[], index: number, backend: Backend): Promise<string | null> {
  const listing = await listDevices(bin, env)
  return listing === null ? null : pickDevice(listing, gpuNames, index, backend)
}

/**
 * A llama-server downloaded in a browser and chosen by hand carries macOS's
 * quarantine flag; Gatekeeper kills the unsigned binary as it starts, and all
 * anyone saw was "exited before it was ready". Runtimes Rorbu installs itself
 * are fetched without the flag and never hit this.
 */
async function quarantineHint(bin: string): Promise<string | null> {
  if (platform !== 'darwin') return null
  try {
    await run('xattr', ['-p', 'com.apple.quarantine', bin], { timeout: 3000 })
  } catch {
    return null // no flag, or no way to tell
  }
  return (
    'macOS blocked this llama-server because it was downloaded from the internet and is not notarized. ' +
    `If you trust it, clear the flag in Terminal with: xattr -dr com.apple.quarantine "${dirname(bin)}" — ` +
    'or install a runtime from Settings → Compute instead.'
  )
}

/** Whether the weights carry a `<arch>.pooling_type` of their own. */
function declaresPooling(path: string): boolean {
  try {
    return Object.keys(readGgufMeta(path).extra).some((key) => key.endsWith('.pooling_type'))
  } catch {
    return false
  }
}

/** Every server there is, so a runtime folder can be released before it is replaced. */
const servers = new Set<LlamaServer>()

function inside(dir: string, file: string): boolean {
  const rel = relative(resolvePath(dir), resolvePath(file))
  return rel !== '' && !rel.startsWith('..') && !isAbsolute(rel)
}

/**
 * Lets go of a runtime folder: background servers (the embedding one) running
 * from it are stopped; a chat model is not unloaded behind the UI's back — that
 * is refused with a message that says which model to unload.
 */
export async function releaseServersIn(dir: string): Promise<void> {
  for (const server of servers) {
    const bin = server.binary
    if (!server.running || !bin || !inside(dir, bin)) continue
    if (!server.releasable) {
      throw new Error('The loaded model is running from this runtime. Unload it first, then try again.')
    }
    await server.stop()
  }
}

runtimes.setReleaser(releaseServersIn)

/**
 * Owns one llama-server child process. Only one model is resident at a time,
 * which is what "keep model warm" and the VRAM budget both assume.
 */
export class LlamaServer extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | null = null
  private endpointUrl: string | null = null
  private stderrTail: string[] = []
  /**
   * Processes we stopped on purpose, so their exit reads as deliberate whenever
   * it arrives. A single flag was cleared as soon as `stop` returned, and after
   * a hard kill that is before the process has actually gone — its exit then
   * landed during the next start, reported a crash, and cleared the new
   * process's place along with its own.
   */
  private stopped = new WeakSet<ChildProcessWithoutNullStreams>()

  private outputTail = ''
  private offload: Offload | null = null
  private readonly logName: string
  private logFile: LogFile | null = null
  /** The binary the running process was started from. */
  binary: string | null = null
  /** Whether it may be stopped to free its runtime folder (nothing on screen depends on it). */
  readonly releasable: boolean

  /**
   * @param killGraceMs How long a process gets to exit on SIGTERM before SIGKILL.
   * @param options.logName The log file (in the logs folder) its output goes to.
   * @param options.releasable See `releaseServersIn`.
   */
  constructor(
    private readonly killGraceMs = 4000,
    options: { logName?: string; releasable?: boolean } = {}
  ) {
    super()
    this.logName = options.logName ?? 'llama-server'
    this.releasable = options.releasable ?? false
    servers.add(this)
  }

  private get log(): LogFile {
    this.logFile ??= logFile(this.logName)
    return this.logFile
  }

  private resetOutput(): void {
    this.outputTail = ''
    this.offload = null
  }

  /** Everything the runtime prints goes to its log file, and the offload line is picked out of it. */
  private output(text: string): void {
    this.log.write(text)
    // A line can arrive split across two chunks; keep enough of the last one.
    const window = this.outputTail + text
    this.offload = parseOffload(window) ?? this.offload
    this.outputTail = window.slice(-200)
    this.emit('log', text)
  }

  get endpoint(): string | null {
    return this.endpointUrl
  }

  get running(): boolean {
    return Boolean(this.child && !this.child.killed)
  }

  /**
   * @param mode `'embedding'` starts the server for vector extraction instead of
   * chat: no chat template, the model's own pooling, and the embedding routes
   * switched on. An embedding model has no chat template to apply and `--jinja`
   * on one is at best noise.
   */
  async start(model: InstalledModel, contextLength: number, mode: ServerMode = 'chat'): Promise<LaunchResult> {
    await this.stop()

    const resolved = await runtimes.resolveBinary()
    if (!resolved) {
      throw new Error(
        'No llama.cpp runtime installed. Open Settings → Compute and install one, or point Rorbu at an existing llama-server binary.'
      )
    }

    let hw = await hardwareSnapshot()
    const c = settings.get().compute
    const backend = resolved.backend
    const port = await freePort()
    const build = await runtimes.buildOf(resolved.path)

    const env = { ...process.env }
    if (platform !== 'win32') {
      const libDir = dirname(resolved.path)
      env.DYLD_LIBRARY_PATH = [libDir, env.DYLD_LIBRARY_PATH].filter(Boolean).join(':')
      env.LD_LIBRARY_PATH = [libDir, env.LD_LIBRARY_PATH].filter(Boolean).join(':')
    }
    // CUDA numbers GPUs fastest-first by default, nvidia-smi — where the list
    // in Settings comes from — by PCI bus. Make them agree.
    env.CUDA_DEVICE_ORDER ??= 'PCI_BUS_ID'

    // A build without --fit gets the layer count our own estimate arrived at,
    // against the memory free now that the previous model is gone.
    let gpuLayersThatFit: number | null = null
    if (backend !== 'cpu' && c.gpuLayers === 'auto' && (build === null || build < FIT_BUILD)) {
      try {
        invalidateHardwareCache()
        hw = await hardwareSnapshot(true)
        gpuLayersThatFit = gpuLayersFor(fitInputFromGguf(readGgufMeta(model.path), contextLength), hw.inferenceBudgetBytes)
      } catch {
        /* an unreadable header: every layer on the GPU, as before */
      }
    }

    const device =
      backend !== 'cpu' && hw.gpus.length > 1
        ? await deviceFor(resolved.path, env, hw.gpus.map((g) => g.model), c.gpuIndex, backend)
        : null

    const args = serverArgs({
      modelPath: model.path,
      alias: model.id,
      port,
      contextLength,
      mode,
      backend,
      compute: c,
      physicalCores: hw.cpu.physicalCores,
      gpuCount: hw.gpus.length,
      projector: mode === 'chat' && model.projector && existsSync(model.projector) ? model.projector : null,
      declaresPooling: mode === 'embedding' ? declaresPooling(model.path) : undefined,
      build,
      gpuLayersThatFit,
      device
    })

    const commandLine = `${resolved.path} ${args.join(' ')}`
    this.log.write(`\n=== ${new Date().toISOString()} ${commandLine}\n`)
    this.emit('log', commandLine)

    const child = spawn(resolved.path, args, {
      cwd: dirname(resolved.path),
      env,
      windowsHide: true
    }) as ChildProcessWithoutNullStreams

    this.child = child
    this.binary = resolved.path
    if (child.pid) notePid(child.pid, resolved.path)
    this.stderrTail = []
    this.resetOutput()

    child.stdout.on('data', (d: Buffer) => this.output(d.toString()))
    child.stderr.on('data', (d: Buffer) => {
      const text = d.toString()
      this.stderrTail.push(text)
      if (this.stderrTail.length > 40) this.stderrTail.shift()
      this.output(text)
    })
    child.on('exit', (code, signal) => {
      if (child.pid) forgetPid(child.pid)
      const deliberate = this.stopped.has(child)
      this.log.write(`=== exited (code ${code ?? '-'}, signal ${signal ?? '-'}${deliberate ? ', stopped by Rorbu' : ''})\n`)
      if (this.child === child) {
        this.child = null
        this.endpointUrl = null
      }
      this.emit('exit', { code, signal, stderr: this.stderrTail.join(''), deliberate })
    })
    child.on('error', (err) => this.emit('error', err))

    const endpoint = `http://127.0.0.1:${port}`
    // Mapping a large model takes minutes; the machine should not doze off in them.
    const release = keepAwake('loading a model')
    try {
      await this.waitForHealth(endpoint, child)
    } catch (err) {
      const hint = await quarantineHint(resolved.path)
      throw hint ? new Error(`${(err as Error).message}\n\n${hint}`) : err
    } finally {
      release()
    }
    this.endpointUrl = endpoint

    const listing = backend === 'cpu' || this.offload ? null : await listDevices(resolved.path, env)
    const observed = observedBackend(backend, args, this.offload, listing === null ? null : listsDevice(listing, backend))
    const offloadNote = this.offload ? `${this.offload.layers}/${this.offload.total} layers on the GPU` : 'offload not reported'
    this.log.write(`=== ready on ${observed.backend} (${offloadNote})\n`)
    if (observed.warning) {
      console.warn('[runtime]', observed.warning)
      this.emit('warning', observed.warning)
    }
    return {
      endpoint,
      backend: observed.backend,
      contextLength,
      pid: child.pid ?? -1,
      offload: this.offload,
      warning: observed.warning
    }
  }

  private async waitForHealth(endpoint: string, child: ChildProcessWithoutNullStreams): Promise<void> {
    const deadline = Date.now() + 10 * 60_000 // big models genuinely take minutes to map
    let lastError = ''
    while (Date.now() < deadline) {
      // A process ended by a signal — a crash, or our own stop — leaves the
      // exit code empty. Looking at that alone kept asking a dead port for ten
      // minutes, with every other load queued up behind it.
      if (!child.pid || child.exitCode !== null || child.signalCode !== null) {
        const how = child.signalCode ? `was ended by ${child.signalCode}` : 'exited'
        throw new Error(`llama-server ${how} before it was ready.\n${this.stderrTail.slice(-8).join('')}`)
      }
      try {
        const res = await fetch(`${endpoint}/health`, { signal: AbortSignal.timeout(2500) })
        if (res.ok) {
          const body = (await res.json()) as { status?: string }
          if (!body.status || body.status === 'ok') return
          this.emit('loading', body.status)
        } else if (res.status === 503) {
          this.emit('loading', 'loading model')
        }
      } catch (err) {
        lastError = (err as Error).message
      }
      await new Promise((r) => setTimeout(r, 600))
    }
    throw new Error(`llama-server did not become healthy in time (${lastError})`)
  }

  async stop(): Promise<void> {
    const child = this.child
    if (!child) return
    this.child = null
    this.endpointUrl = null
    this.stopped.add(child)
    await new Promise<void>((resolve) => {
      let settled = false
      let hardKill: NodeJS.Timeout | null = null
      const done = (): void => {
        if (settled) return
        settled = true
        if (hardKill) clearTimeout(hardKill)
        resolve()
      }
      child.once('exit', done)
      // Armed before the signal, so a kill that throws still clears it.
      hardKill = setTimeout(() => {
        try {
          child.kill('SIGKILL')
        } catch {
          /* already gone */
        }
        done()
      }, this.killGraceMs)
      try {
        if (platform === 'win32') child.kill()
        else child.kill('SIGTERM')
      } catch {
        done()
      }
    })
  }
}

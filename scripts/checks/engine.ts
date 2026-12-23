import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { existsSync, statSync } from 'node:fs'
import { createServer, request, type Server } from 'node:http'
import { join } from 'node:path'
import { CURATED } from '@core/catalog/curated'
import { Downloader, type DownloaderDeps } from '../../src/main/catalog/downloader'
import { hubRefusal } from '../../src/main/catalog/huggingface'
import { LlamaServer } from '../../src/main/engine/llamaServer'
import { localServer } from '../../src/main/server/openaiServer'
import { settings } from '../../src/main/store/settings'
import { check } from './check'

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

async function until(test: () => boolean, ms = 5000): Promise<boolean> {
  const end = Date.now() + ms
  while (!test() && Date.now() < end) await wait(25)
  return test()
}

async function listen(server: Server): Promise<number> {
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
  const address = server.address()
  return typeof address === 'object' && address ? address.port : 0
}

async function testCrashWhileLoading(): Promise<void> {
  console.log('\nA runtime that dies while loading')
  const child = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'pipe' })
  await once(child, 'spawn')
  const gone = once(child, 'exit')
  child.kill('SIGKILL')
  await gone
  check('ended by a signal, it has no exit code', child.exitCode === null && child.signalCode === 'SIGKILL')
  // The health check is private; what matters is that it gives up at once.
  const server = new LlamaServer() as unknown as { waitForHealth(endpoint: string, c: typeof child): Promise<void> }
  const result = await Promise.race([
    server.waitForHealth('http://127.0.0.1:9', child).then(() => 'ready', (e: Error) => e.message),
    wait(4000).then(() => 'still waiting')
  ])
  check('the load fails right away and says how it ended', result.includes('SIGKILL'), result)
}

async function testDownloadRetry(dir: string): Promise<void> {
  console.log('\nTrying a failed download again')
  const size = 400_000
  const ranges: (string | undefined)[] = []
  let drop = true
  const server = createServer((req, res) => {
    ranges.push(req.headers.range)
    const from = Number(/bytes=(\d+)-/.exec(req.headers.range ?? '')?.[1] ?? 0)
    res.writeHead(from ? 206 : 200, {
      'content-length': String(size - from),
      ...(from ? { 'content-range': `bytes ${from}-${size - 1}/${size}` } : {})
    })
    if (!drop) return void res.end(Buffer.alloc(size - from, 1))
    res.write(Buffer.alloc(150_000, 1))
    setTimeout(() => res.destroy(), 50)
  })
  const port = await listen(server)
  const deps: DownloaderDeps = {
    storeFile: () => join(dir, 'downloads.json'),
    modelsDir: () => join(dir, 'models'),
    offline: () => false,
    token: () => '',
    userAgent: () => 'test',
    register: async () => true,
    inUse: () => false
  }
  const downloads = new Downloader(deps)
  const options = { repo: 'o/r', modelName: 'M', quant: 'Q4_K_M', parts: [{ path: 'm-Q4_K_M.gguf', sizeBytes: size, url: `http://127.0.0.1:${port}/m` }] }
  const job = downloads.start(options)
  const now = () => downloads.list().find((j) => j.id === job.id)
  check('a dropped connection is an error', await until(() => now()?.status === 'error'), now()?.status)
  check('which keeps what arrived', statSync(`${job.destPath}.part`).size > 0)

  downloads.resume(job.id)
  check('“Try again” asks the server again', await until(() => ranges.length === 2 && now()?.status === 'error'), `${ranges.length} requests`)
  check('from where it stopped', /^bytes=[1-9]\d*-$/.test(ranges[1] ?? ''), ranges[1])

  drop = false
  const again = downloads.start(options)
  check('so does starting the same download', again.id === job.id && again.status !== 'error' && !again.error, again.status)
  check('and it finishes', await until(() => now()?.status === 'done') && existsSync(job.destPath), now()?.error ?? now()?.status)
  check('with no error left on it', !now()?.error)
  server.close()
}

function ask(port: number, headers: Record<string, string> = {}): Promise<number> {
  return new Promise((resolve) => {
    const req = request({ host: '127.0.0.1', port, path: '/v1/models', headers }, (res) => {
      res.resume()
      resolve(res.statusCode ?? 0)
    })
    req.on('error', () => resolve(0))
    req.end()
  })
}

async function testServerFollowsSettings(): Promise<void> {
  console.log('\nThe local server follows its settings')
  const before = settings.get().server
  // Not loopback by name, yet reachable only from this machine: a stand-in for
  // listening on the network.
  settings.patch({ server: { enabled: true, host: '::ffff:127.0.0.1', port: 0, apiKey: 'secret' } })
  try {
    await localServer.start()
    const port = localServer.state.port
    const host = { host: '192.168.1.5' }
    check('on the network it wants the key', (await ask(port, host)) === 401)
    settings.patch({ server: { apiKey: '' } })
    check('an emptied field does not open it', (await ask(port, host)) === 401)
    await localServer.applySettings()
    check('it stops instead and says why', !localServer.state.running && Boolean(localServer.state.error), JSON.stringify(localServer.state))
    settings.patch({ server: { apiKey: 'other' } })
    await localServer.applySettings()
    check('with a new key it is back', localServer.state.running && (await ask(localServer.state.port, { ...host, authorization: 'Bearer other' })) === 200)
    settings.patch({ server: { host: '127.0.0.1' } })
    await localServer.applySettings()
    check('“this machine only” takes effect at once', localServer.state.host === '127.0.0.1' && (await ask(localServer.state.port, host)) === 403)
    await localServer.stop()
    settings.patch({ server: { port: 1 } })
    await localServer.applySettings()
    check('a stopped server stays stopped', !localServer.state.running)
  } finally {
    await localServer.stop()
    settings.patch({ server: before })
  }
}

function testCatalogueFacts(): void {
  console.log('\nThe curated list')
  const coder = CURATED.find((c) => c.id === 'qwen3-coder-30b')
  check('the coder model points at a repository that exists', coder?.repo === 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF', coder?.repo)
  check('the research licence is named as one', CURATED.find((c) => c.id === 'qwen2.5-coder-3b')?.license === 'qwen-research')
  check('a refusal allows for a model that is not there', /no such model/.test(hubRefusal(401, 'x')))
}

/** The runtime, downloads, the local server and what the catalogue claims. */
export async function run(dir: string): Promise<void> {
  await testCrashWhileLoading()
  await testDownloadRetry(dir)
  await testServerFollowsSettings()
  testCatalogueFacts()
}

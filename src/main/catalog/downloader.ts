import { EventEmitter } from 'node:events'
import {
  createReadStream,
  createWriteStream,
  existsSync,
  mkdirSync,
  renameSync,
  rmSync,
  statSync,
  type WriteStream
} from 'node:fs'
import { dirname, basename, isAbsolute, relative, resolve } from 'node:path'
import { createHash, randomUUID } from 'node:crypto'
import { Readable } from 'node:stream'
import { app } from 'electron'
import type { DownloadJob, VariantPart } from '@shared/types'
import { settings } from '../store/settings'
import { models } from '../models/registry'
import { paths } from '../paths'
import { JsonFile } from '../store/jsonStore'
import { drained, freeBytes, SPACE_MARGIN_BYTES } from '../disk'
import { bytes } from '@shared/format'
import { externalFetch } from '../net'
import { friendlyMessage } from '@core/errors'
import { hubRefusal } from './huggingface'
import { keepAwake } from '../power'

/**
 * Everything the downloader needs from the rest of the app, in one place.
 *
 * Injected rather than imported at the call sites so the transfer logic — the
 * part that has lost people forty gigabytes — can be driven against a local
 * server in the self-test, without Electron or the real settings file.
 */
export interface DownloaderDeps {
  /** Where unfinished jobs are written down between launches. */
  storeFile: () => string
  modelsDir: () => string
  offline: () => boolean
  token: () => string
  userAgent: () => string
  /** Adds a finished download to the library; null means it was not a usable model. */
  register: (path: string) => Promise<unknown>
  /** True when a finished file belongs to an installed model and must survive a cancel. */
  inUse: (path: string) => boolean
}

/** Read lazily: this module is imported long before `app.whenReady()`. */
const appDeps: DownloaderDeps = {
  storeFile: () => paths.downloadsFile(),
  modelsDir: () => settings.get().storage.modelsDir,
  offline: () => settings.get().privacy.offlineMode,
  token: () => settings.get().privacy.huggingFaceToken.trim(),
  userAgent: () => `Rorbu/${app.getVersion()}`,
  register: (path) => models.add(path),
  // A vision projector is shared by every quantisation of a repo, so a second
  // download of the same repo lists it as one of its parts too.
  inUse: (path) => models.list().some((m) => m.path === path || m.projector === path)
}

/**
 * Where a repo's file lands under the models folder. `.` and `/` are allowed
 * in a repo name, so `../../x` used to resolve outside it; segments that are
 * empty, `.` or `..` are dropped, and the result is held inside the root.
 */
export function destinationFor(root: string, repo: string, filename: string): string {
  const folder = repo
    .replace(/[^a-zA-Z0-9._/-]/g, '_')
    .split('/')
    .filter((segment) => segment && segment !== '.' && segment !== '..')
    .join('/')
  const name = basename(filename.replace(/\\/g, '/'))
  const dest = resolve(root, folder || '_', name === '..' || name === '.' || !name ? '_' : name)
  const rel = relative(resolve(root), dest)
  if (!rel || rel.startsWith('..') || isAbsolute(rel)) throw new Error(`Refusing to write outside the models folder: ${repo}/${filename}`)
  return dest
}

const OFFLINE_MESSAGE = 'Offline mode is on — switch it off in Settings → Privacy to download models.'

/** Waits for the file handle to actually be gone, not just for `end()` to return. */
function closeStream(out: WriteStream): Promise<void> {
  return new Promise<void>((resolve) => {
    if (out.destroyed || out.closed) return resolve()
    out.once('close', () => resolve())
    out.end()
  })
}

interface StartOptions {
  repo: string
  modelName: string
  quant: string
  /**
   * Every file the quantisation needs. A split model has several, and all of
   * them have to land before the first shard is worth handing to llama-server.
   */
  parts: VariantPart[]
}

/** What survives a restart: the job and the files it still owes. */
interface PersistedDownloads {
  jobs: { job: DownloadJob; parts: VariantPart[] }[]
}

export class Downloader extends EventEmitter {
  private jobs = new Map<string, DownloadJob>()
  private store: JsonFile<PersistedDownloads> | null = null
  private controllers = new Map<string, AbortController>()
  /**
   * The files each job owns, kept out of the DownloadJob itself so resolved
   * URLs never cross to the renderer — they can carry credentials in a query
   * string after a redirect.
   */
  private parts = new Map<string, VariantPart[]>()
  /**
   * The transfer currently attached to a job. Resuming has to wait for the
   * previous one to let go of the file, or two writers end up appending to the
   * same `.part`.
   */
  private inFlight = new Map<string, Promise<void>>()

  constructor(private readonly deps: DownloaderDeps = appDeps) {
    super()
  }

  private get file(): JsonFile<PersistedDownloads> {
    if (!this.store) this.store = new JsonFile<PersistedDownloads>(this.deps.storeFile(), () => ({ jobs: [] }))
    return this.store
  }

  /**
   * Brings back whatever was in flight when the app last closed.
   *
   * The `.part` file always survived and would have been resumed correctly —
   * but the job list was memory-only, so after a crash there was no row left in
   * the UI to press Resume on. At forty gigabytes that is the difference between
   * an annoyance and an evening.
   */
  restore(): void {
    if (this.jobs.size) return
    for (const { job, parts } of this.file.read().jobs) {
      if (job.status === 'done' || job.status === 'cancelled') continue
      this.jobs.set(job.id, { ...job, status: 'paused', bytesPerSec: 0, etaSeconds: 0 })
      this.parts.set(job.id, parts)
    }
  }

  /** Only unfinished work is worth writing down; a finished job is just a model. */
  private persist(): void {
    const jobs = [...this.jobs.values()]
      .filter((j) => j.status !== 'done' && j.status !== 'cancelled')
      .map((job) => ({ job, parts: this.parts.get(job.id) ?? [] }))
    this.file.write({ jobs })
  }

  list(): DownloadJob[] {
    return [...this.jobs.values()].sort((a, b) => b.startedAt - a.startedAt)
  }

  private publish(job: DownloadJob): void {
    const previous = this.jobs.get(job.id)
    this.jobs.set(job.id, job)
    // Every delta would write the file two or three times a second; only a
    // change of status is worth recording.
    if (previous?.status !== job.status) this.persist()
    this.emit('progress', job)
  }

  private destFor(repo: string, filename: string): string {
    return destinationFor(this.deps.modelsDir(), repo, filename)
  }

  start(opts: StartOptions): DownloadJob {
    // The catalogue refuses to talk to Hugging Face while offline, but a
    // curated repo falls back to a synthesised variant table rather than
    // throwing — which left this the one path that still reached the network.
    if (this.deps.offline()) throw new Error(OFFLINE_MESSAGE)
    if (!opts.parts.length) throw new Error('That quantisation has no files to download')

    const destPath = this.destFor(opts.repo, opts.parts[0].path)
    const existing = this.list().find((j) => j.destPath === destPath && j.status !== 'done' && j.status !== 'cancelled')
    if (existing) {
      // Asking for it again is asking for it to go on.
      if (existing.status === 'error' || existing.status === 'paused') {
        this.parts.set(existing.id, opts.parts)
        this.resume(existing.id)
      }
      return this.jobs.get(existing.id) ?? existing
    }

    // The whole set, before anything starts. Each part checks for itself too,
    // but a 120 GB model in three shards otherwise found out at shard three.
    const needed = opts.parts.reduce((n, p) => {
      const dest = this.destFor(opts.repo, p.path)
      const have = existsSync(dest) ? statSync(dest).size : existsSync(`${dest}.part`) ? statSync(`${dest}.part`).size : 0
      return n + Math.max(0, (p.sizeBytes || 0) - have)
    }, 0)
    const root = this.deps.modelsDir()
    const free = freeBytes(existsSync(root) ? root : dirname(root))
    const tooBig = needed > 0 && free !== null && free < needed + SPACE_MARGIN_BYTES

    const job: DownloadJob = {
      id: randomUUID(),
      repo: opts.repo,
      filename: basename(opts.parts[0].path),
      modelName: opts.modelName,
      quant: opts.quant,
      destPath,
      totalBytes: opts.parts.reduce((n, p) => n + p.sizeBytes, 0),
      receivedBytes: 0,
      bytesPerSec: 0,
      etaSeconds: 0,
      status: 'queued',
      startedAt: Date.now(),
      partCount: opts.parts.length,
      partIndex: 1
    }
    this.parts.set(job.id, opts.parts)
    if (tooBig) {
      const failed: DownloadJob = {
        ...job,
        status: 'error',
        error: `Not enough disk space: this download needs ${bytes(needed)}, and ${bytes(free!)} is free.`
      }
      this.publish(failed)
      return failed
    }
    this.publish(job)
    this.inFlight.set(job.id, this.run(job))
    return job
  }

  /** Every file this job owns, so a cancel can clear the whole half-set. */
  private destPathsFor(job: DownloadJob): string[] {
    return (this.parts.get(job.id) ?? []).map((p) => this.destFor(job.repo, p.path))
  }

  /**
   * Runs every part of a job in order.
   *
   * A quantisation above roughly 40 GB is published in shards, and only the
   * first one used to be fetched: the length check compared against that one
   * response, `finish` reported the summed total as received, and the library
   * gained an entry that failed at load time with a missing-shard error nobody
   * could act on. All of them land, or none of them count.
   */
  private async run(job: DownloadJob): Promise<void> {
    // A 40 GB download used to stop half way when the machine went to sleep.
    const awake = keepAwake(`downloading ${job.repo}`)
    try {
      await this.transfer(job)
    } finally {
      awake()
    }
  }

  private async transfer(job: DownloadJob): Promise<void> {
    if (this.deps.offline()) {
      this.publish({ ...job, status: 'error', error: OFFLINE_MESSAGE })
      return
    }
    const parts = this.parts.get(job.id) ?? []
    let completedBytes = 0

    for (let i = 0; i < parts.length; i++) {
      const part = parts[i]
      const dest = this.destFor(job.repo, part.path)

      // A part that already landed in full — from an earlier run, or from the
      // pass before a pause — costs nothing to skip.
      if (existsSync(dest) && (!part.sizeBytes || statSync(dest).size === part.sizeBytes)) {
        completedBytes += part.sizeBytes || statSync(dest).size
        continue
      }

      const current = this.jobs.get(job.id)
      if (!current || current.status === 'cancelled' || current.status === 'paused') return
      this.publish({ ...current, partIndex: i + 1, receivedBytes: completedBytes })

      const ok = await this.runPart(job.id, part, dest, completedBytes)
      if (!ok) return
      completedBytes += part.sizeBytes || (existsSync(dest) ? statSync(dest).size : 0)
    }

    const final = this.jobs.get(job.id)
    if (final?.status === 'cancelled' || final?.status === 'paused') return
    await this.finish({ ...job, receivedBytes: completedBytes })
  }

  /**
   * One file. Resolves false when the job should stop — paused, cancelled, or
   * failed — and true when the part is on disk under its final name.
   */
  private async runPart(jobId: string, part: VariantPart, dest: string, baseBytes: number): Promise<boolean> {
    const partPath = `${dest}.part`
    mkdirSync(dirname(dest), { recursive: true })

    let resumeFrom = 0
    if (existsSync(partPath)) {
      try {
        resumeFrom = statSync(partPath).size
      } catch {
        resumeFrom = 0
      }
    }

    // Ask the disk before the network: finding out 30 GB in that the volume is
    // full left a stuck transfer and a .part file nobody could clean up.
    const needed = (part.sizeBytes || 0) - resumeFrom
    const free = freeBytes(dirname(dest))
    if (needed > 0 && free !== null && free < needed + SPACE_MARGIN_BYTES) {
      const current = this.jobs.get(jobId)
      if (current) {
        this.publish({
          ...current,
          status: 'error',
          error: `Not enough disk space: ${bytes(needed)} still to download, ${bytes(free)} free in ${dirname(dest)}.`
        })
      }
      return false
    }

    const controller = new AbortController()
    this.controllers.set(jobId, controller)

    let out: WriteStream | null = null
    try {
      const token = this.deps.token()
      const headers: Record<string, string> = { 'User-Agent': this.deps.userAgent() }
      if (token) headers.Authorization = `Bearer ${token}`
      if (resumeFrom > 0) headers.Range = `bytes=${resumeFrom}-`

      const res = await externalFetch(part.url, { headers, signal: controller.signal, redirect: 'follow' })
      if (res.status === 416) {
        // Already have the whole file.
        renameSync(partPath, dest)
        return await this.verifyPart(jobId, part, dest, baseBytes)
      }
      if (!res.ok) throw new Error(hubRefusal(res.status, basename(part.path)))
      if (!res.body) throw new Error('empty response body')

      const isPartial = res.status === 206
      if (!isPartial) resumeFrom = 0

      const contentLength = Number(res.headers.get('content-length') ?? 0)

      out = createWriteStream(partPath, { flags: isPartial && resumeFrom > 0 ? 'a' : 'w' })
      const writer = out
      const failure: { error: Error | null } = { error: null }
      // An unhandled 'error' on the stream would take the whole process with it.
      writer.on('error', (err: Error) => {
        failure.error = err
      })
      let received = resumeFrom
      let windowBytes = 0
      let windowStart = Date.now()

      const stream = Readable.fromWeb(res.body as never)
      for await (const chunk of stream) {
        const buf = chunk as Buffer
        if (failure.error) throw failure.error
        if (!writer.write(buf)) await drained(writer, controller.signal)
        received += buf.length
        windowBytes += buf.length

        const now = Date.now()
        if (now - windowStart >= 700) {
          const bps = (windowBytes / (now - windowStart)) * 1000
          const current = this.jobs.get(jobId)
          // A chunk can still be buffered when the abort lands; publishing it
          // would flip a paused job back to downloading.
          if (!current || current.status === 'cancelled' || current.status === 'paused') break
          const done = baseBytes + received
          const remaining = Math.max(0, current.totalBytes - done)
          this.publish({
            ...current,
            receivedBytes: done,
            bytesPerSec: bps,
            etaSeconds: bps > 0 ? remaining / bps : 0,
            status: 'downloading'
          })
          windowBytes = 0
          windowStart = now
        }
      }

      await closeStream(writer)
      out = null
      if (failure.error) throw failure.error

      const state = this.jobs.get(jobId)
      if (state?.status === 'paused' || state?.status === 'cancelled') return false

      // A file that is short is a file that will not load. Measure against what
      // this response promised to send.
      const expected = resumeFrom + contentLength
      if (contentLength > 0 && received !== expected) {
        throw new Error(
          `The download stopped at ${received} of ${expected} bytes. Nothing was installed — resume or start it again.`
        )
      }

      renameSync(partPath, dest)
      return await this.verifyPart(jobId, part, dest, baseBytes)
    } catch (err) {
      const state = this.jobs.get(jobId)
      if (state?.status === 'paused' || state?.status === 'cancelled') return false
      // "fetch failed" and "terminated" said nothing about what to do next.
      const message = (err as Error).name === 'AbortError' ? 'Cancelled' : friendlyMessage(err, 'Hugging Face')
      this.publish({ ...(state ?? this.jobs.get(jobId)!), status: 'error', error: message })
      return false
    } finally {
      // Pausing throws out of the read loop with the file still open. Leaving it
      // that way leaks the handle and lets a resumed download append behind a
      // second writer, which is how a resumed file ended up corrupt.
      if (out) await closeStream(out)
      this.controllers.delete(jobId)
    }
  }

  /**
   * Checks the file against the SHA-256 Hugging Face publishes as the LFS oid.
   *
   * The runtime installer has checked its archives against GitHub's digest from
   * the start; model weights — a far larger artefact, mapped straight into a
   * native process — were only ever checked for length. The hash is already in
   * the tree response, so this costs one pass over a file that is on the local
   * disk by now, and it works the same whether the download resumed or not.
   */
  private async verifyPart(jobId: string, part: VariantPart, dest: string, baseBytes: number): Promise<boolean> {
    if (!part.sha256 || !/^[0-9a-f]{64}$/i.test(part.sha256)) return true

    const current = this.jobs.get(jobId)
    if (this.stopped(jobId)) return this.interruptVerify(jobId, dest)
    if (current) this.publish({ ...current, status: 'verifying', bytesPerSec: 0, etaSeconds: 0 })

    const digest = createHash('sha256')
    try {
      for await (const chunk of createReadStream(dest)) {
        // Hashing 40 GB takes minutes. Cancel and Pause used to be overwritten
        // when it finished: the job went back to "downloading", fetched the
        // next shard, registered the model — and then the cancel deleted the
        // second shard from under it, leaving a library entry that could not load.
        if (this.stopped(jobId)) return this.interruptVerify(jobId, dest)
        digest.update(chunk as Buffer)
      }
    } catch (err) {
      if (this.stopped(jobId)) return this.interruptVerify(jobId, dest)
      this.publish({ ...(this.jobs.get(jobId) ?? current!), status: 'error', error: (err as Error).message })
      return false
    }

    const actual = digest.digest('hex')
    if (actual !== part.sha256.toLowerCase()) {
      rmSync(dest, { force: true })
      if (this.stopped(jobId)) return false
      this.publish({
        ...(this.jobs.get(jobId) ?? current!),
        status: 'error',
        error: `${basename(dest)} does not match the checksum Hugging Face published for it. It was deleted rather than installed.`
      })
      return false
    }

    if (this.stopped(jobId)) return this.interruptVerify(jobId, dest)
    const after = this.jobs.get(jobId)
    if (after) this.publish({ ...after, status: 'downloading', receivedBytes: baseBytes + part.sizeBytes })
    return true
  }

  /** True once the user has paused or cancelled the job, or it is gone. */
  private stopped(jobId: string): boolean {
    const status = this.jobs.get(jobId)?.status
    return status === undefined || status === 'paused' || status === 'cancelled'
  }

  /**
   * A check that was cut short proves nothing. A paused file goes back under
   * its `.part` name, so Resume finds it whole (the server answers 416) and
   * checks it again before it counts; a full file under its final name would
   * have been skipped as already verified. A cancelled one is `cancel`'s to
   * delete.
   */
  private interruptVerify(jobId: string, dest: string): false {
    if (this.jobs.get(jobId)?.status === 'paused') {
      try {
        renameSync(dest, `${dest}.part`)
      } catch {
        /* nothing there to put back */
      }
    }
    return false
  }

  private async finish(job: DownloadJob): Promise<void> {
    // Registering is the last step, and only for a set that is all there and
    // all checked — not for one the user has just stopped.
    if (this.stopped(job.id)) return
    this.publish({ ...job, status: 'verifying' })
    const added = await this.deps.register(job.destPath)
    if (!added && this.stopped(job.id)) return
    this.publish({
      ...job,
      status: added ? 'done' : 'error',
      error: added ? undefined : 'Downloaded file is not a readable GGUF',
      receivedBytes: added ? job.totalBytes : job.receivedBytes,
      bytesPerSec: 0,
      etaSeconds: 0,
      finishedAt: Date.now()
    })
  }

  /**
   * Pausing works in every state that is still on its way. It used to work
   * only while bytes were arriving: a job waiting its turn or being checked
   * could only be cancelled, which throws away everything it has.
   */
  pause(id: string): void {
    const job = this.jobs.get(id)
    if (!job || (job.status !== 'downloading' && job.status !== 'queued' && job.status !== 'verifying')) return
    this.publish({ ...job, status: 'paused', bytesPerSec: 0, etaSeconds: 0 })
    this.controllers.get(id)?.abort()
  }

  /**
   * Carries on with a paused download, or with one that failed: what arrived
   * before the connection dropped is still in the `.part` file.
   */
  resume(id: string): void {
    const stored = this.jobs.get(id)
    if (!stored || (stored.status !== 'paused' && stored.status !== 'error')) return
    const job: DownloadJob = { ...stored, error: undefined }
    if (!this.parts.get(id)?.length) {
      this.publish({ ...job, status: 'error', error: 'Dieser Download lässt sich nicht fortsetzen — bitte neu starten.' })
      return
    }
    if (this.deps.offline()) {
      this.publish({ ...job, status: 'error', error: OFFLINE_MESSAGE })
      return
    }
    this.publish({ ...job, status: 'queued' })
    const previous = this.inFlight.get(id) ?? Promise.resolve()
    this.inFlight.set(
      id,
      previous.then(() => this.run(job))
    )
  }

  cancel(id: string): Promise<void> {
    const job = this.jobs.get(id)
    if (!job) return Promise.resolve()
    this.publish({ ...job, status: 'cancelled', bytesPerSec: 0, etaSeconds: 0 })
    this.controllers.get(id)?.abort()
    // Wait for the writer to actually release the file rather than guessing at
    // a delay — removing it underneath an open stream just recreates it.
    const owned = this.destPathsFor(job)
    return (this.inFlight.get(id) ?? Promise.resolve()).then(() => {
      // The cancel landed while the finished, checked set was being added to
      // the library, and that won: it is an installed model now, every shard of
      // it. Deleting what `inUse` does not recognise would take the shards
      // after the first and leave an entry that cannot load.
      if (this.jobs.get(id)?.status === 'done') return
      // A half-downloaded set of shards is not a model, and shard one alone
      // would be indexed as if it were. Take the lot — except a finished file
      // an installed model already uses, like the vision projector every
      // quantisation of a repo shares.
      for (const dest of owned) {
        const doomed = this.deps.inUse(dest) ? [`${dest}.part`] : [`${dest}.part`, dest]
        for (const path of doomed) {
          try {
            rmSync(path, { force: true })
          } catch {
            /* already gone */
          }
        }
      }
      this.jobs.delete(id)
      this.parts.delete(id)
      this.inFlight.delete(id)
      this.persist()
      this.emit('progress', { ...job, status: 'cancelled' })
    })
  }

  /**
   * What quitting does to the transfers in flight: stop them where they are and
   * write them down as paused.
   *
   * Quitting used to cancel them. Cancelling deletes the `.part` file and every
   * finished shard and drops the job from `downloads.json`, so `restore` only
   * ever brought a download back after a crash — an ordinary ⌘Q threw away
   * everything that had arrived. A paused job keeps its files and its row, and
   * Resume carries on with a Range request from the byte it reached.
   */
  async suspendAll(): Promise<void> {
    for (const job of this.list()) {
      if (job.status === 'downloading' || job.status === 'queued' || job.status === 'verifying') {
        this.publish({ ...job, status: 'paused', bytesPerSec: 0, etaSeconds: 0 })
      }
    }
    for (const controller of this.controllers.values()) controller.abort()
    // On disk before the first await: the quit gives this a few seconds at
    // most, and a hash check of a large shard can outlast them.
    this.file.writeNow()
    // Then let every writer close its file, so what is on disk is what counted.
    await Promise.all([...this.inFlight.values()].map((p) => p.catch(() => undefined)))
    this.file.writeNow()
  }
}

export const downloader = new Downloader()

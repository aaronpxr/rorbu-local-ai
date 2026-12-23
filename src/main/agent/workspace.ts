import { execFile, spawnSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { constants, existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmdirSync, rmSync, statSync, unlinkSync } from 'node:fs'
import { copyFile, lstat, mkdir, readdir, readlink, realpath, rm, symlink, unlink, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { promisify } from 'node:util'
import { QUIET_GIT, QUIET_GIT_ENV } from './gitConfig'

const run = promisify(execFile)

/**
 * A scratch copy of the project for commands to run in while edits wait for
 * review (checkup A2).
 *
 * In review mode an edit lives in the overlay until the user accepts it:
 * read_file saw it, but `npm test` read the disk, so the agent "verified" code
 * that had never been on the disk — tests failed for no reason or passed when
 * they should not have. Writing the staged edits into the user's tree for the
 * length of a command would change the tree behind their back. Instead the
 * command runs here: a copy of the project with the staged edits on top, kept
 * in step with the project between commands, so the agent tests what it wrote
 * while the project itself stays as the user left it.
 *
 * - Files are copied with copy-on-write where the filesystem has it (APFS,
 *   btrfs, XFS, ReFS) and plainly elsewhere; a project past `limits` is not
 *   copied at all, and the caller says so instead.
 * - Dependency folders (`node_modules`, virtualenvs, Pods) are linked, not
 *   copied: they are large, and the agent does not edit them.
 * - Caches and build trees that only the toolchain writes are left out and
 *   rebuilt in the copy when a command needs them.
 * - In a git repository the copy is a detached `git worktree` of HEAD, so git
 *   commands work and show the agent's changes, while HEAD, the index and the
 *   working tree of the user's checkout stay untouched.
 */

export interface WorkspaceLimits {
  maxFiles: number
  maxBytes: number
}

export const DEFAULT_LIMITS: WorkspaceLimits = { maxFiles: 25_000, maxBytes: 768 * 1024 * 1024 }

/** Folders linked into the copy rather than copied, at any depth. */
const LINKED = new Set(['node_modules', '.venv', 'venv', 'Pods'])
/** Left out at any depth: the repository itself and pure caches. */
const SKIPPED = new Set(['.git', '.DS_Store', '__pycache__', '.pytest_cache', '.mypy_cache', '.turbo', '.parcel-cache'])
/** Left out at the root only — build trees that are large and rebuilt on demand. */
const SKIPPED_AT_ROOT = new Set(['target', '.gradle', '.next', '.nuxt'])

export type ShadowChange = { path: string; kind: 'created' | 'modified' | 'deleted' }

interface Stamp {
  size: number
  mtimeMs: number
  ino: number
}

interface Entry {
  /** The project file as it was when copied; null for a staged new file. */
  real: Stamp | null
  /** The copy as this workspace left it, to tell a command's writes apart. */
  shadow: Stamp
  /** The staged text written over it, when there was one. */
  staged?: string
}

interface Scan {
  files: Map<string, Stamp>
  /** Linked folders and symlinks: relative path → what the copy should point at. */
  links: Map<string, { target: string; dir: boolean; junction?: boolean }>
}

export class WorkspaceUnavailable extends Error {}

function same(a: Stamp | null | undefined, b: Stamp | null | undefined): boolean {
  return Boolean(a && b && a.size === b.size && a.mtimeMs === b.mtimeMs && a.ino === b.ino)
}

function stampOf(st: { size: number; mtimeMs: number; ino: number }): Stamp {
  return { size: st.size, mtimeMs: st.mtimeMs, ino: st.ino }
}

/** Relative paths use `/` everywhere, as the rest of the agent does. */
function toRel(root: string, full: string): string {
  return relative(root, full).split(sep).join('/')
}

/** Git, with nothing in the project's config able to run a program on our behalf. */
function gitArgs(hooks: string, args: string[]): string[] {
  return ['-c', `core.hooksPath=${hooks}`, ...QUIET_GIT, ...args]
}

export class ShadowWorkspace {
  readonly root: string
  private manifest = new Map<string, Entry>()
  /** Files a command created or rewrote that stay in the copy (build output). */
  private outputs = new Map<string, Stamp>()
  private created = false
  private gitMode = false
  private readonly hooks: string

  constructor(
    readonly projectRoot: string,
    readonly base: string,
    readonly limits: WorkspaceLimits = DEFAULT_LIMITS
  ) {
    // The pid in the name tells a leftover from a crashed session apart from a
    // copy that is in use.
    this.root = join(base, `ws-${process.pid}-${randomUUID().slice(0, 8)}`)
    this.hooks = join(base, 'no-hooks')
  }

  get usesGit(): boolean {
    return this.gitMode
  }

  /**
   * Brings the copy in line with the project plus `staged` (relative path →
   * text), creating it on first use. Throws `WorkspaceUnavailable` with a
   * reason the agent can be told when there is no copy to be had.
   */
  async sync(staged: Map<string, string>): Promise<void> {
    const scan = await this.scan(this.projectRoot, true)
    if (!this.created) await this.create()

    const copies: [string, Stamp][] = []
    for (const [rel, stamp] of scan.files) {
      if (staged.has(rel)) continue
      const entry = this.manifest.get(rel)
      if (entry && entry.staged === undefined && same(entry.real, stamp)) {
        const now = await this.shadowStamp(rel)
        if (same(entry.shadow, now)) continue
      }
      copies.push([rel, stamp])
    }
    await inBatches(copies, 32, async ([rel, stamp]) => {
      const target = await this.placeFor(rel)
      if (!target) return
      await copyFile(join(this.projectRoot, rel), target, constants.COPYFILE_FICLONE)
      this.manifest.set(rel, { real: stamp, shadow: (await this.shadowStamp(rel))! })
      this.outputs.delete(rel)
    })

    // Gone from the project, and not staged as a new file.
    for (const rel of [...this.manifest.keys()]) {
      if (scan.files.has(rel) || staged.has(rel)) continue
      await this.removeFile(rel)
      this.manifest.delete(rel)
    }

    for (const [rel, text] of staged) {
      const entry = this.manifest.get(rel)
      if (entry?.staged === text && same(entry.shadow, await this.shadowStamp(rel))) continue
      // The repository's own files are the user's to change: a staged edit in
      // there waits for its Accept and does not reach the copy.
      if (rel.split('/').some((part) => part.toLowerCase() === '.git')) continue
      const target = await this.placeFor(rel)
      if (!target) throw new WorkspaceUnavailable(`${rel} is inside a folder the copy only links to`)
      await writeFile(target, text, 'utf8')
      this.manifest.set(rel, { real: scan.files.get(rel) ?? null, shadow: (await this.shadowStamp(rel))!, staged: text })
      this.outputs.delete(rel)
    }

    for (const [rel, link] of scan.links) {
      const target = join(this.root, rel)
      if (await lstat(target).catch(() => null)) continue
      if (!(await this.owns(target))) continue
      try {
        await mkdir(dirname(target), { recursive: true })
        // A junction (absolute, needs no privilege on Windows) for the linked
        // dependency folders; the project's own links keep their target as
        // written. Elsewhere the type is ignored.
        await symlink(link.target, target, link.junction ? 'junction' : link.dir ? 'dir' : 'file')
      } catch {
        /* a link the copy cannot have; a command that needs it will say so */
      }
    }
  }

  /**
   * What the last command did to the copy: files it created, rewrote or
   * deleted, against what `sync` left there. Build output already reported
   * once is not reported again unless it changes.
   */
  async changes(): Promise<ShadowChange[]> {
    const scan = await this.scan(this.root, false)
    const out: ShadowChange[] = []
    for (const [rel, stamp] of scan.files) {
      const entry = this.manifest.get(rel)
      if (entry) {
        if (!same(entry.shadow, stamp)) out.push({ path: rel, kind: 'modified' })
      } else if (!same(this.outputs.get(rel), stamp)) {
        out.push({ path: rel, kind: 'created' })
      }
    }
    for (const rel of this.manifest.keys()) if (!scan.files.has(rel)) out.push({ path: rel, kind: 'deleted' })
    return out.sort((a, b) => a.path.localeCompare(b.path))
  }

  /**
   * Leaves these paths as the command left them: build output, or a change
   * that is now staged. A later `sync` still replaces them if the project's
   * own copy of the file changes.
   */
  async keep(paths: string[]): Promise<void> {
    for (const rel of paths) {
      const now = await this.shadowStamp(rel)
      const entry = this.manifest.get(rel)
      if (entry && now) entry.shadow = now
      else if (entry && !now) this.manifest.delete(rel)
      else if (now) this.outputs.set(rel, now)
    }
  }

  /** Which of these paths git ignores; in a copy without git, the usual output folders. */
  async ignored(paths: string[], fallback: (rel: string) => boolean): Promise<Set<string>> {
    if (!paths.length) return new Set()
    if (!this.gitMode) return new Set(paths.filter(fallback))
    return new Promise((resolvePromise) => {
      const child = execFile(
        'git',
        gitArgs(this.hooks, ['check-ignore', '-z', '--stdin']),
        { cwd: this.root, timeout: 10_000, windowsHide: true, maxBuffer: 8 * 1024 * 1024 },
        (_err, stdout) => resolvePromise(new Set(String(stdout ?? '').split('\0').filter(Boolean)))
      )
      child.stdin?.end(paths.join('\0') + '\0')
    })
  }

  /**
   * Takes back what a command created that is not being kept. What it
   * rewrote is set back by the next `sync`, which sees the copy differ.
   */
  async discard(paths: string[]): Promise<void> {
    for (const rel of paths) {
      if (!this.manifest.has(rel)) await this.removeFile(rel)
    }
  }

  /** The copy's text for a path, or null when it is not a file there. */
  read(rel: string): Buffer | null {
    try {
      return readFileSync(join(this.root, rel))
    } catch {
      return null
    }
  }

  /** Removes the copy, and its worktree entry in the user's repository. */
  dispose(): void {
    if (!this.created) return
    this.created = false
    live.delete(this)
    removeCopy(this.root, this.projectRoot)
    this.manifest.clear()
    this.outputs.clear()
  }

  /* ------------------------------------------------------------- private */

  /**
   * Whether `target` lies in the copy itself, with every link on the way
   * followed. Dependency folders are links into the user's project, and a
   * workspace package inside them links on to real sources: writing "into the
   * copy" through one of those changed the project, and cleaning up deleted
   * from it.
   */
  private async owns(target: string): Promise<boolean> {
    let parent = dirname(target)
    for (;;) {
      const real = await realpath(parent).catch(() => null)
      if (real !== null) {
        const rel = relative(await realpath(this.root), real)
        return rel === '' || (rel.split(sep)[0] !== '..' && !isAbsolute(rel))
      }
      // A link that points nowhere yet could be given a target by `mkdir`.
      if ((await lstat(parent).catch(() => null))?.isSymbolicLink()) return false
      const up = dirname(parent)
      if (up === parent) return false
      parent = up
    }
  }

  /** The path to write `rel` at, with its folder made, or null when that is not in the copy. */
  private async placeFor(rel: string): Promise<string | null> {
    const target = join(this.root, rel)
    if (!(await this.owns(target))) return null
    await mkdir(dirname(target), { recursive: true })
    await removeIfNotFile(target)
    return target
  }

  private async removeFile(rel: string): Promise<void> {
    const target = join(this.root, rel)
    if (await this.owns(target)) await rm(target, { force: true })
  }

  private async shadowStamp(rel: string): Promise<Stamp | null> {
    const st = await lstat(join(this.root, rel)).catch(() => null)
    return st?.isFile() ? stampOf(st) : null
  }

  private async create(): Promise<void> {
    mkdirSync(this.base, { recursive: true, mode: 0o700 })
    mkdirSync(this.hooks, { recursive: true })
    sweepLeftovers(this.base)

    this.gitMode = await this.addWorktree()
    if (!this.gitMode) mkdirSync(this.root, { recursive: true, mode: 0o700 })
    this.created = true
    track(this)
  }

  /**
   * A detached worktree of HEAD at `root`, without a checkout — the files come
   * from the project, not from HEAD, so the user's uncommitted work is in the
   * copy too — and with an index read from HEAD, so `git status` and
   * `git diff` there show what differs from the last commit. Only for a
   * project that is the top of its repository and has a commit; anything else
   * gets a plain folder.
   */
  private async addWorktree(): Promise<boolean> {
    const git = async (args: string[], cwd: string): Promise<string | null> => {
      try {
        const { stdout } = await run('git', gitArgs(this.hooks, args), { cwd, timeout: 20_000, windowsHide: true })
        return stdout.trim()
      } catch {
        return null
      }
    }
    const top = await git(['rev-parse', '--show-toplevel'], this.projectRoot)
    if (!top || !samePath(top, this.projectRoot)) return false
    if ((await git(['rev-parse', '--verify', '-q', 'HEAD^{commit}'], this.projectRoot)) === null) return false
    if ((await git(['worktree', 'add', '--detach', '--no-checkout', this.root, 'HEAD'], this.projectRoot)) === null) {
      return false
    }
    if ((await git(['read-tree', 'HEAD'], this.root)) === null) {
      removeCopy(this.root, this.projectRoot)
      return false
    }
    return true
  }

  /**
   * Every file under `dir`, with the dependency folders and symlinks noted
   * rather than followed. Counted against the limits when it is the project.
   */
  private async scan(dir: string, project: boolean): Promise<Scan> {
    const files = new Map<string, Stamp>()
    const links = new Map<string, { target: string; dir: boolean; junction?: boolean }>()
    let bytes = 0

    const walk = async (current: string, depth: number): Promise<void> => {
      let entries
      try {
        entries = await readdir(current, { withFileTypes: true })
      } catch {
        return
      }
      for (const entry of entries) {
        const name = entry.name
        if (SKIPPED.has(name)) continue
        if (current === dir && SKIPPED_AT_ROOT.has(name)) continue
        const full = join(current, name)
        const rel = toRel(dir, full)
        if (LINKED.has(name) && (entry.isDirectory() || entry.isSymbolicLink())) {
          if (project) links.set(rel, { target: full, dir: true, junction: true })
          continue
        }
        if (entry.isSymbolicLink()) {
          if (project) {
            const target = await readlink(full).catch(() => null)
            const isDir = statDir(full)
            if (target !== null) links.set(rel, { target, dir: isDir })
          }
          continue
        }
        if (entry.isDirectory()) {
          if (depth < 40) await walk(full, depth + 1)
          continue
        }
        if (!entry.isFile()) continue
        const st = await lstat(full).catch(() => null)
        if (!st) continue
        files.set(rel, stampOf(st))
        if (project) {
          bytes += st.size
          if (files.size > this.limits.maxFiles) {
            throw new WorkspaceUnavailable(`the project has more than ${this.limits.maxFiles} files to copy`)
          }
          if (bytes > this.limits.maxBytes) {
            throw new WorkspaceUnavailable(`the project is larger than ${Math.round(this.limits.maxBytes / 1024 / 1024)} MB`)
          }
        }
      }
    }

    await walk(dir, 0)
    return { files, links }
  }
}

function statDir(path: string): boolean {
  try {
    return statSync(path).isDirectory()
  } catch {
    return false
  }
}

async function removeIfNotFile(path: string): Promise<void> {
  const st = await lstat(path).catch(() => null)
  if (!st || st.isFile()) return
  if (st.isSymbolicLink()) await unlink(path).catch(() => undefined)
  else await rm(path, { recursive: true, force: true })
}

async function inBatches<T>(items: T[], size: number, fn: (item: T) => Promise<void>): Promise<void> {
  for (let i = 0; i < items.length; i += size) await Promise.all(items.slice(i, i + size).map(fn))
}

function samePath(a: string, b: string): boolean {
  try {
    return realpathSync.native(resolve(a)) === realpathSync.native(resolve(b))
  } catch {
    return resolve(a) === resolve(b)
  }
}

/**
 * Where a worktree's administrative folder is, read from its `.git` file — so
 * removing a copy never depends on git agreeing to do it.
 */
function worktreeAdmin(copy: string): string | null {
  try {
    const text = readFileSync(join(copy, '.git'), 'utf8')
    const match = /^gitdir:\s*(.+)$/m.exec(text)
    if (!match) return null
    const admin = resolve(copy, match[1].trim())
    // Only ever a folder inside some repository's `worktrees/`.
    return dirname(admin).endsWith(`${sep}worktrees`) ? admin : null
  } catch {
    return null
  }
}

/**
 * Takes every link out of the copy before anything deletes it recursively.
 *
 * On Windows the dependency folders are junctions, and git's own recursive
 * delete is known to have followed those into the folder they point at — which
 * here is the user's real `node_modules`.
 */
function unlinkAll(dir: string): void {
  let entries
  try {
    entries = readdirSync(dir, { withFileTypes: true })
  } catch {
    return
  }
  for (const entry of entries) {
    const full = join(dir, entry.name)
    if (entry.isSymbolicLink()) {
      try {
        unlinkSync(full)
      } catch {
        try {
          rmdirSync(full)
        } catch {
          /* rmSync does not follow links, so nothing outside is at risk */
        }
      }
    } else if (entry.isDirectory()) unlinkAll(full)
  }
}

function removeCopy(copy: string, projectRoot: string | null): void {
  const admin = worktreeAdmin(copy)
  unlinkAll(copy)
  if (admin && projectRoot) {
    spawnSync('git', [...QUIET_GIT, 'worktree', 'remove', '--force', copy], {
      cwd: projectRoot,
      timeout: 20_000,
      windowsHide: true,
      env: { ...process.env, ...QUIET_GIT_ENV }
    })
  }
  rmSync(copy, { recursive: true, force: true })
  // `git worktree remove` cleans this up itself; if git was not there to do
  // it, the entry would show in `git worktree list` until a prune.
  if (admin && existsSync(admin)) {
    try {
      const pointsAt = readFileSync(join(admin, 'gitdir'), 'utf8').trim()
      if (samePathLoose(dirname(pointsAt), copy)) rmSync(admin, { recursive: true, force: true })
    } catch {
      /* not ours to remove */
    }
  }
}

function samePathLoose(a: string, b: string): boolean {
  const norm = (p: string): string => resolve(p).replace(/[\\/]+$/, '')
  return norm(a) === norm(b) || (isAbsolute(a) && samePath(a, b))
}

/** Copies in use, removed when the app exits; a crash leaves them to the next sweep. */
const live = new Set<ShadowWorkspace>()
let exitHooked = false

function track(workspace: ShadowWorkspace): void {
  live.add(workspace)
  if (exitHooked) return
  exitHooked = true
  process.once('exit', () => {
    for (const ws of [...live]) ws.dispose()
  })
}

let swept = false

/** Copies a crashed session left behind: another pid in the name. */
function sweepLeftovers(base: string): void {
  if (swept) return
  swept = true
  let names: string[]
  try {
    names = readdirSync(base)
  } catch {
    return
  }
  for (const name of names) {
    const match = /^ws-(\d+)-/.exec(name)
    if (!match || Number(match[1]) === process.pid) continue
    removeCopy(join(base, name), null)
  }
}

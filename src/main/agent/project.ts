import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { existsSync, readFileSync, type Dirent } from 'node:fs'
import { readdir } from 'node:fs/promises'
import { join, basename, dirname, relative, resolve, isAbsolute, sep } from 'node:path'
import { QUIET_GIT, readGit } from './gitConfig'
import type { FileNode, ProjectInfo, WorkingTreeFile } from '@shared/types'
import { paths } from '../paths'
import { JsonFile } from '../store/jsonStore'
import { realLocation } from './tools'

const run = promisify(execFile)

const IGNORED = new Set([
  'node_modules', '.git', 'dist', 'build', 'out', '.next', '.nuxt', 'target', '.venv', 'venv',
  '__pycache__', '.cache', '.turbo', '.parcel-cache', 'vendor', '.gradle', 'Pods', '.idea',
  'coverage', '.pytest_cache', '.mypy_cache', 'release', '.DS_Store'
])

let recentStore: JsonFile<{ paths: string[] }> | null = null
function recent(): JsonFile<{ paths: string[] }> {
  if (!recentStore) recentStore = new JsonFile(paths.recentProjectsFile(), () => ({ paths: [] }))
  return recentStore
}

/**
 * Whether `path` is inside a git work tree, by looking for `.git` in it and
 * every folder above it — a folder or, in a worktree or submodule, a file.
 * Cheap enough for a list; `repoOf` asks git itself where it matters.
 */
function insideGitTree(path: string): boolean {
  let dir = resolve(path)
  for (;;) {
    if (existsSync(join(dir, '.git'))) return true
    const parent = dirname(dir)
    if (parent === dir) return false
    dir = parent
  }
}

export function recentProjects(): ProjectInfo[] {
  return recent()
    .read()
    .paths.filter((p) => existsSync(p))
    .map((p) => ({ path: p, name: basename(p), branch: null, dirtyCount: 0, isGit: insideGitTree(p) }))
}

export function rememberProject(path: string): void {
  recent().update((s) => ({ paths: [path, ...s.paths.filter((p) => p !== path)].slice(0, 12) }))
}

/**
 * The renderer is our own code, but the project channels take a path from it
 * and nothing else bounds them — a bug or an injected string would otherwise
 * read anything on the disk. Only directories the user has actually opened
 * count, and `rememberProject` is what puts one on that list.
 *
 * Both sides are compared where they really are, through any symlinks. As
 * written, a link inside the project that points out of it (`notes -> ~/.ssh`)
 * passed, and the file preview read whatever was behind it (checkup L3). The
 * agent's tools already resolved links this way; the renderer's channels now
 * hold to the same bound.
 */
export function isInsideKnownProject(target: string): boolean {
  const real = realLocation(target)
  return recent()
    .read()
    .paths.some((root) => {
      const rel = relative(realLocation(root), real)
      return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
    })
}

/** Every call here only reads, except the two in `commit`, which say so. */
const git = readGit

/**
 * Where `path` sits in its repository: the repository's top folder and the
 * path from there to `path` (`packages/app/`, or empty at the top), or null
 * outside one.
 *
 * Only a `.git` directly inside the project used to count, so a package in a
 * monorepo — opened on its own — was "not a git repo": no branch, no status
 * badges, no commit panel (checkup L6).
 */
export async function repoOf(path: string): Promise<{ top: string; prefix: string } | null> {
  const out = await git(path, ['rev-parse', '--show-toplevel', '--show-prefix'])
  if (out === null) return null
  const [top, prefix = ''] = out.split('\n')
  return top ? { top: top.trim(), prefix: prefix.trim() } : null
}

/**
 * `git status` for the project, as `[code, path, from?]` with paths relative to
 * the project.
 *
 * NUL-separated and unquoted, which is the only reliable way to read a path
 * with a space or a non-ASCII character in it: the line format quoted
 * `src/ä.ts` as `"src/\303\244.ts"`, and read `R  old -> new` as one path
 * (checkup L5). Porcelain paths are relative to the top of the repository, so
 * a project in a subfolder has its prefix taken off, and `-- .` keeps the
 * rest of the repository out.
 */
async function statusEntries(path: string, prefix: string): Promise<{ code: string; path: string; from?: string }[] | null> {
  const status = await git(path, ['status', '--porcelain=v1', '-uall', '-z', '--', '.'])
  if (status === null) return null
  const local = (p: string): string => (prefix && p.startsWith(prefix) ? p.slice(prefix.length) : p)
  const out: { code: string; path: string; from?: string }[] = []
  const entries = status.split('\0').filter(Boolean)
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i]
    if (entry.length < 4) continue
    const code = entry.slice(0, 2)
    // A rename carries its old path as the next record.
    const renamed = code[0] === 'R' || code[1] === 'R' || code[0] === 'C'
    const from = renamed ? entries[++i] : undefined
    out.push({ code, path: local(entry.slice(3)), ...(from ? { from: local(from) } : {}) })
  }
  return out
}

export async function projectInfo(path: string): Promise<ProjectInfo> {
  const repo = await repoOf(path)
  let branch: string | null = null
  let dirtyCount = 0
  if (repo) {
    branch = (await git(path, ['rev-parse', '--abbrev-ref', 'HEAD']))?.trim() ?? null
    dirtyCount = (await statusEntries(path, repo.prefix))?.length ?? 0
  }
  return { path, name: basename(path), branch, dirtyCount, isGit: repo !== null }
}

export async function gitStatusMap(path: string): Promise<Map<string, FileNode['gitStatus']>> {
  const map = new Map<string, FileNode['gitStatus']>()
  const repo = await repoOf(path)
  if (!repo) return map
  for (const { code, path: file } of (await statusEntries(path, repo.prefix)) ?? []) {
    const flag: FileNode['gitStatus'] = code.includes('?')
      ? '?'
      : code.includes('A')
        ? 'A'
        : code.includes('D')
          ? 'D'
          : code.includes('U')
            ? 'U'
            : 'M'
    map.set(file.split('/').join(sep), flag)
  }
  return map
}

export async function fileTree(root: string, maxDepth = 4): Promise<FileNode[]> {
  const status = await gitStatusMap(root)

  /**
   * Async, and reading the entry type off the directory listing rather than
   * stat-ing every file. This ran synchronously on the main process, so every
   * refresh froze the window for the length of the walk. Symlinks are neither
   * file nor directory here and are skipped, which also rules out cycles.
   */
  const build = async (dir: string, depth: number): Promise<FileNode[]> => {
    let entries: Dirent[]
    try {
      entries = await readdir(dir, { withFileTypes: true })
    } catch {
      return []
    }
    const nodes: FileNode[] = []
    for (const entry of entries) {
      const name = entry.name
      if (IGNORED.has(name)) continue
      if (name.startsWith('.') && name !== '.env.example' && name !== '.github') continue
      const full = join(dir, name)
      const rel = relative(root, full)
      if (entry.isDirectory()) {
        nodes.push({
          name,
          path: full,
          relPath: rel,
          isDir: true,
          children: depth > 0 ? await build(full, depth - 1) : undefined,
          expanded: depth >= maxDepth - 1
        })
      } else if (entry.isFile()) {
        nodes.push({ name, path: full, relPath: rel, isDir: false, gitStatus: status.get(rel) })
      }
    }
    return nodes.sort((a, b) => {
      if (a.isDir !== b.isDir) return a.isDir ? -1 : 1
      return a.name.localeCompare(b.name)
    })
  }

  return build(root, maxDepth)
}

/** Compact tree text handed to the model so it knows the shape of the project. */
export function treeOutline(nodes: FileNode[], prefix = '', limit = 400): string {
  const lines: string[] = []
  const walk = (list: FileNode[], indent: string): void => {
    for (const n of list) {
      if (lines.length >= limit) return
      lines.push(`${indent}${n.name}${n.isDir ? '/' : ''}`)
      if (n.children) walk(n.children, `${indent}  `)
    }
  }
  walk(nodes, prefix)
  if (lines.length >= limit) lines.push('… (truncated)')
  return lines.join('\n')
}

export function readProjectContext(root: string): string {
  const bits: string[] = []
  for (const name of ['CLAUDE.md', 'AGENTS.md', 'README.md', 'package.json', 'Cargo.toml', 'pyproject.toml', 'go.mod']) {
    const p = join(root, name)
    if (!existsSync(p)) continue
    try {
      const text = readFileSync(p, 'utf8')
      bits.push(`<${name}>\n${text.slice(0, 4000)}\n</${name}>`)
    } catch {
      /* unreadable, skip */
    }
    if (bits.length >= 3) break
  }
  return bits.join('\n\n')
}

/* ------------------------------------------------------------- committing */

/**
 * The working tree, as a list of changed files with their diffs.
 *
 * The Code workspace showed a branch name and a dirty count and stopped there,
 * so accepting the agent's edits meant leaving the app to see what had actually
 * changed and to commit it. `git status` already ran for the file tree; this is
 * the same information plus the diff, which the app can already render.
 */
export async function workingTree(root: string): Promise<WorkingTreeFile[]> {
  const repo = await repoOf(root)
  if (!repo) return []
  const entries = await statusEntries(root, repo.prefix)
  if (entries === null) return []

  const out: WorkingTreeFile[] = []
  for (const { code, path, from } of entries) {
    const staged = code[0] !== ' ' && code[0] !== '?'
    out.push({
      path,
      ...(from ? { from } : {}),
      staged,
      untracked: code === '??',
      status: code.includes('?') ? '?' : code.includes('A') ? 'A' : code.includes('D') ? 'D' : code.includes('R') ? 'R' : 'M'
    })
  }
  return out.sort((a, b) => a.path.localeCompare(b.path))
}

/** The diff for one path, staged or not, as unified text. */
export async function fileDiff(root: string, path: string, staged: boolean): Promise<string> {
  const rel = relative(resolve(root), resolve(root, path))
  if (rel.startsWith('..') || isAbsolute(rel)) throw new Error('That file is outside the project')

  const args = staged ? ['diff', '--cached', '--', rel] : ['diff', '--', rel]
  const text = await git(root, args)
  if (text?.trim()) return text
  // An untracked file has nothing to diff against; show it as an addition.
  const full = join(root, rel)
  if (!existsSync(full)) return ''
  try {
    const content = readFileSync(full, 'utf8')
    if (content.includes('\0')) return '(binary file)'
    return content
      .split('\n')
      .slice(0, 2000)
      .map((line) => `+${line}`)
      .join('\n')
  } catch {
    return '(unreadable)'
  }
}

/**
 * Stages `paths` and commits exactly those (or everything already staged, when
 * `paths` is empty).
 *
 * The commit panel lets you tick files, but a plain `git commit` takes the whole
 * index: a file you had staged elsewhere and unticked here was committed anyway.
 * `--only` with the ticked paths commits what was asked for and leaves the rest
 * staged, as it was. A rename brings its old path along, or the old file would
 * stay behind in the commit.
 *
 * Deliberately not a general git front end: this exists so the agent's work can
 * be committed without leaving the app, and anything beyond that is better done
 * in a real client. Nothing here pushes.
 */
export async function commit(root: string, message: string, paths: string[]): Promise<{ hash: string; subject: string }> {
  if (!(await repoOf(root))) throw new Error('That project is not a git repository')
  const subject = message.trim()
  if (!subject) throw new Error('A commit needs a message')

  const picked: string[] = []
  for (const path of paths) {
    const rel = relative(resolve(root), resolve(root, path))
    if (rel.startsWith('..') || isAbsolute(rel)) throw new Error(`${path} is outside the project`)
    // `--` so a path that looks like a flag cannot become one.
    const added = await run('git', [...QUIET_GIT, 'add', '--', rel], { cwd: root, timeout: 20_000, windowsHide: true }).catch(() => null)
    if (added === null) throw new Error(`Could not stage ${path}`)
    picked.push(rel.split(sep).join('/'))
  }
  for (const file of await workingTree(root)) {
    if (file.from && picked.includes(file.path) && !picked.includes(file.from)) picked.push(file.from)
  }

  const staged = await git(root, ['diff', '--cached', '--name-only'])
  if (!staged?.trim()) throw new Error('Nothing is staged to commit')

  try {
    // execFile, not a shell — a message with quotes or newlines is just an
    // argument and needs no escaping. Hooks get two minutes: a lint-staged
    // pre-commit routinely needs more than the fifteen seconds this allowed.
    const only = picked.length ? ['--only', '--', ...picked] : []
    await run('git', [...QUIET_GIT, 'commit', '-m', subject, ...only], { cwd: root, timeout: 120_000, windowsHide: true })
  } catch (err) {
    const detail = (err as { stderr?: string; stdout?: string }).stderr || (err as { stdout?: string }).stdout || ''
    throw new Error(detail.trim().split('\n').slice(0, 3).join(' ') || (err as Error).message, { cause: err })
  }

  const hash = (await git(root, ['rev-parse', '--short', 'HEAD']))?.trim() ?? ''
  return { hash, subject }
}

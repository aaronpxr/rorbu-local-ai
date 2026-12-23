import {
  readFileSync,
  writeFileSync,
  existsSync,
  statSync,
  readdirSync,
  mkdirSync,
  realpathSync,
  type Dirent
} from 'node:fs'
import { join, resolve, relative, dirname, basename, isAbsolute, sep } from 'node:path'
import { spawn, spawnSync, type ChildProcess } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { platform } from 'node:process'
import type { AgentPermissions, PendingEdit, RetrievalHit } from '@shared/types'
import type { ToolSchema } from '@core/engine/openaiClient'
import { checkCommand, checkRead, checkWrite, isSecretPath, type Decision } from './permissions'
import { applyShellPath } from '../shellEnv'
import { diffText } from '@core/agent/diff'
import { gitRunsProgram } from './gitConfig'
import { forgetSandboxExec, launchFor, networkNotice, sandboxFailed, workingSandboxExec } from './sandbox'
import { clipMiddle } from '@core/engine/context'
import { grepInWorker, type GrepFile } from './grepWorker'
import { WorkspaceUnavailable, type ShadowWorkspace } from './workspace'
import {
  detectEol,
  EDIT_MAX_BYTES,
  forDisplay,
  READ_WHOLE_BYTES,
  readText,
  streamLines,
  stripBom,
  withBom,
  withEol,
  type TextRead
} from './textFile'

const IGNORED_DIRS = new Set([
  'node_modules', '.git', 'dist', 'build', 'out', '.next', 'target', '.venv', 'venv',
  '__pycache__', '.cache', '.turbo', 'vendor', 'coverage', 'release', 'Pods'
])

/** Bounds on a model-supplied search. It runs in a worker, which is stopped at the budget. */
const GREP_BUDGET_MS = 5000
const MAX_GREP_LINE = 2000
const GREP_MAX_FILE = 2 * 1024 * 1024

export interface ToolContext {
  projectRoot: string
  perms: AgentPermissions
  /** Staged content keyed by absolute path, so the agent reads its own uncommitted edits. */
  overlay: Map<string, string>
  pendingEdits: PendingEdit[]
  log: (kind: string, text: string, detail?: string, level?: 'normal' | 'warn' | 'error') => void
  /** Resolves once the user has answered an approval prompt. */
  requestApproval: (kind: 'command' | 'write' | 'read', summary: string, detail: string) => Promise<boolean>
  /** Semantic search over the project index, injected so tools stay filesystem-only. */
  search: (query: string, limit: number) => Promise<RetrievalHit[]>
  /** Whether there is an index, and how many files changed since it was built. */
  searchStatus: () => { exists: boolean; changedFiles?: number }
  signal: AbortSignal
  /**
   * The scratch copy commands run in while edits wait for review. Optional:
   * without one, a command runs against the disk and says what it missed.
   */
  workspace?: () => ShadowWorkspace | null
}

export interface ToolResult {
  ok: boolean
  output: string
  files?: { path: string; added: number; removed: number }[]
  editIds?: string[]
  stepDone?: { summary: string }
}

/* --------------------------------------------------------------- helpers */

function abs(ctx: ToolContext, p: string): string {
  return isAbsolute(p) ? resolve(p) : resolve(ctx.projectRoot, p)
}

function rel(ctx: ToolContext, p: string): string {
  const r = relative(ctx.projectRoot, p)
  return r.startsWith('..') ? p : r.split(sep).join('/')
}

/**
 * The file as the agent should see it: its staged text when there is one,
 * else what is on disk — with how it was read, so a write can keep the line
 * endings and the byte-order mark, and refuse a file that is not UTF-8.
 */
function currentRead(ctx: ToolContext, absPath: string, maxBytes = EDIT_MAX_BYTES): TextRead {
  const staged = ctx.overlay.get(absPath)
  if (staged !== undefined) return { kind: 'text', text: staged, eol: detectEol(staged), bom: staged.startsWith('\uFEFF') }
  return readText(absPath, maxBytes)
}

/** Why a file cannot be written as text, or null when it can. */
function notWritable(shown: string, read: TextRead): string | null {
  if (read.kind === 'directory') return `${shown} is a directory`
  if (read.kind === 'binary') return `${shown} is a binary file; Rorbu only edits text files`
  if (read.kind === 'encoding') {
    return `${shown} is not UTF-8 (${read.encoding}). Rorbu only edits UTF-8 files, so it left this one alone rather than rewrite its characters.`
  }
  if (read.kind === 'large') return `${shown} is ${Math.round(read.size / 1024 / 1024)} MB — too large to edit here`
  return null
}

/**
 * Where a path really is, through any symlinks — for a path that does not exist
 * yet too, by resolving its nearest existing ancestor.
 *
 * The project bound compared paths as written, so a link inside the project
 * that points out of it (`docs -> ~`) passed "stay inside the project" for
 * every file behind it. Both sides of the comparison go through this.
 */
export function realLocation(path: string): string {
  let current = resolve(path)
  const rest: string[] = []
  for (;;) {
    try {
      return join(realpathSync.native(current), ...rest)
    } catch {
      const parent = dirname(current)
      if (parent === current) return resolve(path)
      rest.unshift(basename(current))
      current = parent
    }
  }
}

function readDecision(ctx: ToolContext, path: string): Decision {
  return checkRead(realLocation(path), realLocation(ctx.projectRoot), ctx.perms)
}

function writeDecision(ctx: ToolContext, path: string): Decision {
  return checkWrite(realLocation(path), realLocation(ctx.projectRoot), ctx.perms)
}

/**
 * Credential-looking files in the project, project-relative — a few at most,
 * which is all a reason needs. Walked only when a command is about to read the
 * whole tree, so `grep -r` can say which secrets it would pass through.
 */
export function secretsIn(root: string, limit = 5): string[] {
  const found: string[] = []
  walkFiles(root, (p) => {
    if (found.length >= limit) return
    const r = relative(root, p).split(sep).join('/')
    if (isSecretPath(r)) found.push(r)
  })
  return found
}

/** Translates a glob into a regexp. Supports `**`, `*`, `?` and `{a,b}`. */
function globToRegExp(pattern: string): RegExp {
  let out = ''
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i]
    if (c === '*') {
      if (pattern[i + 1] === '*') {
        out += '.*'
        i++
        if (pattern[i + 1] === '/') i++
      } else out += '[^/]*'
    } else if (c === '?') out += '[^/]'
    else if (c === '{') {
      const end = pattern.indexOf('}', i)
      if (end === -1) out += '\\{'
      else {
        // `{*.ts,*.tsx}` is the shape models write most; a bare `*` inside the
        // alternation was left as-is and made the whole pattern a SyntaxError.
        out += `(${pattern
          .slice(i + 1, end)
          .split(',')
          .map((s) =>
            s
              .split('**')
              .map((part) => part.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '[^/]*').replace(/\?/g, '[^/]'))
              .join('.*')
          )
          .join('|')})`
        i = end
      }
    } else if ('.+^$()|[]\\'.includes(c)) out += `\\${c}`
    else out += c
  }
  return new RegExp(`^${out}$`)
}

function walkFiles(root: string, onFile: (p: string) => void, depth = 8): void {
  let entries: Dirent[]
  try {
    // withFileTypes answers "file or directory?" from the directory entry, which
    // saves a stat syscall per file across the whole tree.
    entries = readdirSync(root, { withFileTypes: true })
  } catch {
    return
  }
  for (const entry of entries) {
    const name = entry.name
    if (IGNORED_DIRS.has(name) || name === '.DS_Store') continue
    const full = join(root, name)
    if (entry.isDirectory()) {
      if (depth > 0) walkFiles(full, onFile, depth - 1)
    } else if (entry.isFile()) onFile(full)
  }
}

/**
 * Whether an edit goes to a secrets file or into `.git`, seen through
 * symlinks: a link named `config` that points into `.git` is `.git`. Such an
 * edit waits for its own Accept (checkup M3).
 */
export function isSensitiveEdit(projectRoot: string, absPath: string): boolean {
  const path = relative(realLocation(projectRoot), realLocation(absPath)).split(sep).join('/')
  return isSecretPath(path)
}

/**
 * Stages a change, as one pending edit per file.
 *
 * Every write used to stage an edit of its own, each diffed against the one
 * before. Two edits to one file then depended on their order: accepting the
 * second first failed with a misleading "changed on disk", and rejecting them
 * out of order left the agent reading a version that was on neither the disk
 * nor the screen. A later change to a file with an edit still waiting is folded
 * into that edit — the diff is always from the file on disk to the newest text —
 * and an edit that ends up changing nothing is dropped.
 *
 * Returns the pending edit (null when nothing is left pending) and what this
 * call itself changed, which is what the step reports.
 */
function stageEdit(
  ctx: ToolContext,
  absPath: string,
  oldText: string,
  newText: string
): { edit: PendingEdit | null; added: number; removed: number } {
  const delta = diffText(oldText, newText)
  ctx.overlay.set(absPath, newText)

  const open = ctx.pendingEdits.find((e) => e.absPath === absPath && !e.applied)
  if (open) {
    const combined = diffText(open.oldText, newText)
    if (!combined.added && !combined.removed && !open.isNew) {
      ctx.pendingEdits.splice(ctx.pendingEdits.indexOf(open), 1)
      ctx.overlay.delete(absPath)
      return { edit: null, added: delta.added, removed: delta.removed }
    }
    Object.assign(open, { newText, hunks: combined.hunks, added: combined.added, removed: combined.removed })
    return { edit: open, added: delta.added, removed: delta.removed }
  }

  const edit: PendingEdit = {
    id: randomUUID(),
    path: rel(ctx, absPath),
    absPath,
    oldText,
    newText,
    hunks: delta.hunks,
    added: delta.added,
    removed: delta.removed,
    isNew: oldText.length === 0 && !existsSync(absPath),
    applied: false,
    sensitive: isSensitiveEdit(ctx.projectRoot, absPath) || undefined
  }
  ctx.pendingEdits.push(edit)
  return { edit, added: delta.added, removed: delta.removed }
}

/**
 * Writes a staged edit to disk.
 *
 * Refuses when the file has moved on since the diff was taken — saving in an
 * editor during a run used to be overwritten without a word, because the edit
 * carries the whole new text and simply replaced whatever was there.
 */
export function applyEdit(edit: PendingEdit): void {
  if (!edit.isNew && existsSync(edit.absPath)) {
    let onDisk: string | null
    try {
      onDisk = readFileSync(edit.absPath, 'utf8')
    } catch {
      onDisk = null
    }
    if (onDisk !== null && onDisk !== edit.oldText) {
      throw new Error(
        `${edit.path} has changed on disk since the agent read it. Nothing was written — reject this edit and let the agent look again.`
      )
    }
  }
  mkdirSync(dirname(edit.absPath), { recursive: true })
  writeFileSync(edit.absPath, edit.newText, 'utf8')
}

/* ----------------------------------------------------------------- tools */

export const TOOL_SCHEMAS: ToolSchema[] = [
  {
    type: 'function',
    function: {
      name: 'read_file',
      description: 'Read a text file from the project. Returns the content with line numbers.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path relative to the project root' },
          offset: { type: 'integer', description: 'First line to return (1-based)' },
          limit: { type: 'integer', description: 'How many lines to return (default 400)' }
        },
        required: ['path']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'list_dir',
      description: 'List the entries of a directory in the project.',
      parameters: {
        type: 'object',
        properties: { path: { type: 'string', description: 'Directory relative to the project root' } },
        required: ['path']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'glob',
      description: 'Find files by glob pattern, e.g. src/**/*.ts.',
      parameters: {
        type: 'object',
        properties: { pattern: { type: 'string' }, limit: { type: 'integer' } },
        required: ['pattern']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'grep',
      description: 'Search file contents with a regular expression.',
      parameters: {
        type: 'object',
        properties: {
          pattern: { type: 'string' },
          glob: { type: 'string', description: 'Restrict to files matching this glob' },
          limit: { type: 'integer' }
        },
        required: ['pattern']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_project',
      description:
        'Search the project by meaning rather than by spelling — describe what you are looking for ' +
        '("where sessions are validated", "the retry logic for downloads") and get the passages that ' +
        'match. Use it to find your way into unfamiliar code; use grep when you know the exact string.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'What you are looking for, in plain language' },
          limit: { type: 'integer', description: 'How many passages to return (default 6)' }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'write_file',
      description: 'Create a file or replace its entire contents.',
      parameters: {
        type: 'object',
        properties: { path: { type: 'string' }, content: { type: 'string' } },
        required: ['path', 'content']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'edit_file',
      description:
        'Replace an exact string in a file. old_string must appear exactly once unless replace_all is true.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string' },
          old_string: { type: 'string' },
          new_string: { type: 'string' },
          replace_all: { type: 'boolean' }
        },
        required: ['path', 'old_string', 'new_string']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'run_command',
      description:
        'Run a shell command in the project directory. Use it to build, test and inspect. ' +
        'While edits are staged for review, it runs in a scratch copy of the project with those edits applied; ' +
        'files it changes there come back as staged edits.',
      parameters: {
        type: 'object',
        properties: {
          command: { type: 'string' },
          reason: { type: 'string', description: 'One short line on why this command is needed' }
        },
        required: ['command']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'think',
      description: 'Record a short line of reasoning in the live log. Use it before a non-obvious decision.',
      parameters: {
        type: 'object',
        properties: { thought: { type: 'string' } },
        required: ['thought']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'step_complete',
      description: 'Call this when the current step is finished, with a one-line summary of what changed.',
      parameters: {
        type: 'object',
        properties: { summary: { type: 'string' } },
        required: ['summary']
      }
    }
  }
]

/**
 * What a turn is allowed to do.
 *
 * `answer` is the same agent with its hands tied: it can look at the project as
 * hard as it likes and then has to talk. Handing it `write_file` and
 * `run_command` for a turn that was only ever going to be an answer is how a
 * question about the code turns into an edit nobody asked for.
 */
export type ToolMode = 'act' | 'answer'

/** The tools an `answer` turn may call. Everything here only reads. */
const READ_ONLY = new Set(['read_file', 'list_dir', 'glob', 'grep', 'search_project', 'think'])

/**
 * The tools to offer this turn.
 *
 * `search_project` is left out when there is no index: advertising a tool that
 * cannot answer spends context on every turn and invites a call that fails.
 */
export function toolSchemasFor(hasIndex: boolean, mode: ToolMode = 'act'): ToolSchema[] {
  return TOOL_SCHEMAS.filter((t) => {
    const name = t.function.name
    if (!hasIndex && name === 'search_project') return false
    // No `step_complete` in answer mode: the turn ends when the model stops
    // calling tools and writes prose, which is the answer itself.
    if (mode === 'answer' && !READ_ONLY.has(name)) return false
    return true
  })
}

type Args = Record<string, unknown>

export async function runTool(name: string, args: Args, ctx: ToolContext): Promise<ToolResult> {
  switch (name) {
    case 'read_file':
      return readFileTool(args, ctx)
    case 'list_dir':
      return listDirTool(args, ctx)
    case 'glob':
      return globTool(args, ctx)
    case 'grep':
      return grepTool(args, ctx)
    case 'search_project':
      return searchProjectTool(args, ctx)
    case 'write_file':
      return writeFileTool(args, ctx)
    case 'edit_file':
      return editFileTool(args, ctx)
    case 'run_command':
      return runCommandTool(args, ctx)
    case 'think': {
      const thought = String(args.thought ?? '').trim()
      ctx.log('think', thought)
      return { ok: true, output: 'noted' }
    }
    case 'step_complete':
      return { ok: true, output: 'step recorded', stepDone: { summary: String(args.summary ?? '').trim() } }
    default:
      return {
        ok: false,
        output: `No tool called ${name}. Available: ${TOOL_SCHEMAS.map((t) => t.function.name).join(', ')}`
      }
  }
}

/** A line longer than this is cut in read_file — minified code is one line. */
const MAX_LINE_CHARS = 2000

function wholeNumber(value: unknown, fallback: number): number {
  const n = Math.floor(Number(value ?? fallback))
  return Number.isFinite(n) ? n : fallback
}

function numberLines(lines: string[], offset: number): string {
  return lines
    .map((line, i) => {
      const text = forDisplay(line)
      const cut = text.length > MAX_LINE_CHARS ? `${text.slice(0, MAX_LINE_CHARS)} … (${text.length - MAX_LINE_CHARS} more characters)` : text
      return `${String(offset + i).padStart(5)}  ${cut}`
    })
    .join('\n')
}

async function readFileTool(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const path = abs(ctx, String(args.path ?? ''))
  const decision = readDecision(ctx, path)
  if (!decision.allowed) return { ok: false, output: decision.reason }
  if (decision.needsApproval) {
    const ok = await ctx.requestApproval('read', `Read ${rel(ctx, path)}`, decision.reason)
    if (!ok) return { ok: false, output: 'You declined that read' }
  }

  const shown = rel(ctx, path)
  const offset = Math.max(1, wholeNumber(args.offset, 1))
  const limit = Math.min(Math.max(1, wholeNumber(args.limit, 400)), 1200)
  const read = currentRead(ctx, path, READ_WHOLE_BYTES)

  switch (read.kind) {
    case 'missing':
      return { ok: false, output: `${shown} does not exist` }
    case 'directory':
      return { ok: false, output: `${shown} is a directory — use list_dir` }
    case 'binary':
      // A PNG read as UTF-8 was tens of thousands of replacement characters
      // in the context, and told the model nothing.
      return { ok: false, output: `${shown} is a binary file (${read.size} bytes); read_file only shows text` }
    case 'large': {
      // Read whole, a 250 MB log held the main process for seconds to show
      // fifty lines. Streamed, it stops at the last line asked for.
      const { lines, atEnd, total } = await streamLines(path, offset, limit)
      ctx.log('read', shown, `${lines.length} lines of a ${Math.round(read.size / 1024 / 1024)} MB file`)
      const more = atEnd ? '' : `\n… more lines follow — pass offset ${offset + lines.length} to read on`
      const size = `${Math.round(read.size / 1024 / 1024)} MB${total !== undefined ? `, ${total} lines` : ''}`
      return { ok: true, output: `${shown} (${size} — read in parts)\n${numberLines(lines, offset)}${more}` }
    }
    case 'encoding': {
      // Shown so the model can still read it, and said so, because an edit
      // will be refused.
      const bytes = readFileSync(path)
      const text = read.encoding.startsWith('UTF-16') ? bytes.subarray(2).toString('utf16le') : bytes.toString('latin1')
      const lines = text.split('\n')
      const slice = lines.slice(offset - 1, offset - 1 + limit)
      ctx.log('read', shown, `${slice.length} lines (${read.encoding})`)
      return {
        ok: true,
        output: `${shown} (${lines.length} lines; ${read.encoding} — shown decoded, and it cannot be edited)\n${numberLines(slice, offset)}`
      }
    }
  }

  const lines = stripBom(read.text).split('\n')
  const slice = lines.slice(offset - 1, offset - 1 + limit)
  ctx.log('read', shown, `${slice.length} lines`)

  const rest = lines.length - (offset - 1 + slice.length)
  const more = rest > 0 ? `\n… ${rest} more lines` : ''
  const endings = read.eol === '\r\n' ? ', CRLF line endings' : ''
  return { ok: true, output: `${shown} (${lines.length} lines${endings})\n${numberLines(slice, offset)}${more}` }
}

/** Names only, no contents — so unlike read_file this never needs an approval. */
function listDirTool(args: Args, ctx: ToolContext): ToolResult {
  const path = abs(ctx, String(args.path ?? '.'))
  const decision = readDecision(ctx, path)
  if (!decision.allowed) return { ok: false, output: decision.reason }
  if (!existsSync(path)) return { ok: false, output: `${rel(ctx, path)} does not exist` }

  const entries = readdirSync(path)
    .filter((n) => !IGNORED_DIRS.has(n) && n !== '.DS_Store')
    .map((n) => {
      const full = join(path, n)
      try {
        return statSync(full).isDirectory() ? `${n}/` : n
      } catch {
        return n
      }
    })
    .sort()
  ctx.log('list', rel(ctx, path), `${entries.length} entries`)
  return { ok: true, output: entries.join('\n') || '(empty)' }
}

function globTool(args: Args, ctx: ToolContext): ToolResult {
  // A bulk search reads the project just as much as read_file does, so it
  // answers to the same switch. Without this, "reading files is off" stopped
  // read_file and list_dir while glob and grep carried on regardless.
  const gate = checkRead(ctx.projectRoot, ctx.projectRoot, ctx.perms)
  if (!gate.allowed) return { ok: false, output: gate.reason }

  const pattern = String(args.pattern ?? '')
  const limit = Math.min(Number(args.limit ?? 200), 500)
  const re = globToRegExp(pattern.startsWith('./') ? pattern.slice(2) : pattern)
  const matches: string[] = []
  walkFiles(ctx.projectRoot, (p) => {
    if (matches.length >= limit) return
    const r = rel(ctx, p)
    // Names alone, but a secrets path is a fact about the project the agent
    // does not need handed to it in a listing.
    if (isSecretPath(r)) return
    if (re.test(r)) matches.push(r)
  })
  ctx.log('search', `glob ${pattern}`, `${matches.length} files`)
  return { ok: true, output: matches.length ? matches.join('\n') : `No files match ${pattern}` }
}

async function grepTool(args: Args, ctx: ToolContext): Promise<ToolResult> {
  // Same gate as glob: grep returns file contents, so it is a read.
  const gate = checkRead(ctx.projectRoot, ctx.projectRoot, ctx.perms)
  if (!gate.allowed) return { ok: false, output: gate.reason }

  const pattern = String(args.pattern ?? '')
  const limit = Math.min(Number(args.limit ?? 80), 300)
  try {
    // Compiling is safe; matching is what can run away, and that happens in
    // the worker.
    new RegExp(pattern, 'i')
  } catch {
    return { ok: false, output: `“${pattern}” is not a valid regular expression` }
  }
  const fileFilter = args.glob ? globToRegExp(String(args.glob)) : null

  const files: GrepFile[] = []
  walkFiles(ctx.projectRoot, (p) => {
    const r = rel(ctx, p)
    // A bulk search must not do what a single read_file would have to ask for.
    if (isSecretPath(r)) return
    if (fileFilter && !fileFilter.test(r)) return
    const staged = ctx.overlay.get(p)
    if (staged !== undefined) {
      files.push({ rel: r, path: p, text: staged })
      return
    }
    try {
      if (statSync(p).size > GREP_MAX_FILE) return
    } catch {
      return
    }
    files.push({ rel: r, path: p })
  })

  // The pattern comes from the model. In the worker, one that backtracks
  // catastrophically costs the search its time budget, not the app its
  // main process (checkup L1).
  const { hits, ranOut } = await grepInWorker(
    { pattern, files, limit, maxLine: MAX_GREP_LINE },
    { budgetMs: GREP_BUDGET_MS, signal: ctx.signal }
  )
  if (ranOut) {
    hits.push(`… search stopped after ${GREP_BUDGET_MS / 1000}s — narrow the pattern or pass a glob`)
  }
  ctx.log('search', `grep ${pattern}`, `${hits.length} matches`)
  return { ok: true, output: hits.length ? hits.join('\n') : `No matches for ${pattern}` }
}

/**
 * Semantic search over the project index.
 *
 * grep answers "where does this string appear", which is only useful once you
 * know the string. On an unfamiliar repository the agent had nothing better than
 * guessing at identifiers — the tree outline it plans against is capped at 400
 * lines and the project docs at three files.
 *
 * Answers to the same read permission the other bulk searches do, and the index
 * itself already left secrets paths out at build time.
 */
async function searchProjectTool(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const gate = checkRead(ctx.projectRoot, ctx.projectRoot, ctx.perms)
  if (!gate.allowed) return { ok: false, output: gate.reason }

  const query = String(args.query ?? '').trim()
  if (!query) return { ok: false, output: 'search_project needs a query' }

  const status = ctx.searchStatus()
  if (!status.exists) {
    return {
      ok: false,
      output:
        'This project has no search index yet, so search_project cannot answer. ' +
        'Use glob and grep instead — the user can build an index from the project header in the Code tab.'
    }
  }

  const limit = Math.min(Math.max(1, Number(args.limit ?? 6)), 20)
  let hits: Awaited<ReturnType<ToolContext['search']>>
  try {
    hits = await ctx.search(query, limit)
  } catch (err) {
    return { ok: false, output: `Search failed: ${(err as Error).message}` }
  }

  ctx.log('search', `search_project ${query}`, `${hits.length} passages`)
  if (!hits.length) return { ok: true, output: `Nothing in the index matches “${query}”.` }

  // A passage from a file that changed since the build quotes old text at old
  // line numbers, and the model used to take those for the file as it is and
  // edit against them. Its own staged edits count too: it reads those files
  // with them applied, the index never saw them.
  const staged = new Set(ctx.pendingEdits.filter((e) => !e.applied).map((e) => e.path))
  const outdated = (h: RetrievalHit): boolean => Boolean(h.stale) || staged.has(h.path)
  const marked = hits.filter(outdated).length
  const note = marked
    ? `${marked} of these passages ${marked === 1 ? 'comes' : 'come'} from a file changed since the index was built ` +
      '(marked CHANGED SINCE INDEXED): the text may be out of date and the line numbers may have moved. ' +
      'read_file it before quoting or editing it.\n\n'
    : ''
  const behind = status.changedFiles ?? 0
  const lag = behind
    ? `The index is ${behind} file${behind === 1 ? '' : 's'} behind the project (edited, added or removed since it was built), ` +
      'so recent code may be missing here: grep finds it.\n\n'
    : ''

  return {
    ok: true,
    output:
      lag +
      note +
      hits
        .map((h) => `${h.path}:${h.startLine}-${h.endLine}  (${h.score})${outdated(h) ? '  CHANGED SINCE INDEXED' : ''}\n${h.text}`)
        .join('\n\n---\n\n')
  }
}

async function writeFileTool(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const path = abs(ctx, String(args.path ?? ''))
  const content = String(args.content ?? '')
  const decision = writeDecision(ctx, path)
  if (!decision.allowed) return { ok: false, output: decision.reason }
  // Applied directly there is no review step, so sensitive paths ask up front.
  if (decision.needsApproval && ctx.perms.writeFiles === 'always') {
    const ok = await ctx.requestApproval('write', `Write ${rel(ctx, path)}`, content.slice(0, 2000))
    if (!ok) return { ok: false, output: 'You declined that write' }
  }

  const read = currentRead(ctx, path)
  const refused = read.kind === 'missing' ? null : notWritable(rel(ctx, path), read)
  if (refused) return { ok: false, output: refused }
  // The model writes `\n` whatever the file uses; a CRLF file stays CRLF and
  // keeps its byte-order mark rather than being rewritten line by line.
  const old = read.kind === 'text' ? read.text : ''
  const next = read.kind === 'text' ? withBom(withEol(content, read.eol), read.bom) : content
  if (old === next) return { ok: true, output: `${rel(ctx, path)} already has that content` }

  const { edit, added, removed } = stageEdit(ctx, path, old, next)
  if (edit && ctx.perms.writeFiles === 'always') {
    try {
      applyEdit(edit)
      edit.applied = true
    } catch (err) {
      return { ok: false, output: (err as Error).message }
    }
  }
  const shown = rel(ctx, path)
  ctx.log('write', shown, `+${added} −${removed}`)
  return {
    ok: true,
    output: edit
      ? `${edit.isNew ? 'Created' : 'Rewrote'} ${shown} (+${added} −${removed})${ctx.perms.writeFiles === 'always' ? '' : ' — staged for review'}`
      : `${shown} is back to what is on disk — nothing left to review`,
    files: [{ path: shown, added, removed }],
    editIds: edit ? [edit.id] : []
  }
}

async function editFileTool(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const path = abs(ctx, String(args.path ?? ''))
  const oldString = String(args.old_string ?? '')
  const newString = String(args.new_string ?? '')
  const replaceAll = Boolean(args.replace_all)

  const decision = writeDecision(ctx, path)
  if (!decision.allowed) return { ok: false, output: decision.reason }

  const read = currentRead(ctx, path)
  if (read.kind === 'missing') {
    return { ok: false, output: `${rel(ctx, path)} does not exist — use write_file to create it` }
  }
  const refused = notWritable(rel(ctx, path), read)
  if (refused || read.kind !== 'text') return { ok: false, output: refused ?? `${rel(ctx, path)} cannot be edited` }
  const content = read.text
  if (!oldString) return { ok: false, output: 'old_string cannot be empty' }

  // read_file shows lines without their `\r`, so the model copies them with
  // `\n`. In a CRLF file that never matched a multi-line old_string, and a
  // new_string with line breaks put `\n`-only lines into a CRLF file.
  const crlf = read.eol === '\r\n'
  const asFile = crlf ? withEol(oldString, '\r\n') : oldString
  const find = content.includes(asFile) ? asFile : oldString
  const replacement = crlf ? withEol(newString, '\r\n') : newString

  const occurrences = content.split(find).length - 1
  if (occurrences === 0) {
    return {
      ok: false,
      output: `old_string was not found in ${rel(ctx, path)}. Read the file again and copy the text exactly.`
    }
  }
  if (occurrences > 1 && !replaceAll) {
    return {
      ok: false,
      output: `old_string appears ${occurrences} times in ${rel(ctx, path)}. Add more surrounding context, or pass replace_all.`
    }
  }

  // Not `content.replace(oldString, newString)`: with a string pattern the
  // replacement is still read for `$&`, `$1`, `$$` and friends, so a new_string
  // carrying a dollar sign — regex source, jQuery, a shell variable — was
  // silently rewritten into something the model never asked for. Splitting on
  // the first occurrence keeps the "replace once" behaviour without that.
  const at = content.indexOf(find)
  const next = replaceAll
    ? content.split(find).join(replacement)
    : content.slice(0, at) + replacement + content.slice(at + find.length)

  // The same question write_file asks. Applied directly there is no review
  // step, and edit_file asked nothing at all — so `.git/config` could gain a
  // `core.fsmonitor` command that the allow-listed `git status` then ran.
  if (decision.needsApproval && ctx.perms.writeFiles === 'always') {
    const ok = await ctx.requestApproval(
      'write',
      `Edit ${rel(ctx, path)}`,
      `${decision.reason}\n\n− ${oldString.slice(0, 800)}\n+ ${newString.slice(0, 800)}`
    )
    if (!ok) return { ok: false, output: 'You declined that edit' }
  }

  const { edit, added, removed } = stageEdit(ctx, path, content, next)
  if (edit && ctx.perms.writeFiles === 'always') {
    try {
      applyEdit(edit)
      edit.applied = true
    } catch (err) {
      return { ok: false, output: (err as Error).message }
    }
  }
  const shown = rel(ctx, path)
  ctx.log('edit', shown, `+${added} −${removed}`)
  return {
    ok: true,
    output: edit
      ? `Edited ${shown} (+${added} −${removed})${ctx.perms.writeFiles === 'always' ? '' : ' — staged for review'}`
      : `${shown} is back to what is on disk — nothing left to review`,
    files: [{ path: shown, added, removed }],
    editIds: edit ? [edit.id] : []
  }
}

/** Output past this is dropped; the model reads the head and the exit code. */
const MAX_OUTPUT = 4 * 1024 * 1024
/** How long a stopped command gets to exit on SIGTERM before SIGKILL. */
const KILL_GRACE_MS = 2000

/**
 * Signals a command and everything it started.
 *
 * `exec`'s timeout and `child.kill()` only ever reached the shell. Whatever the
 * shell had started — the dev server behind `npm run dev`, a test watcher, the
 * node process behind `npm test` — carried on as an orphan, holding its port,
 * after the agent had been told the command was over. On POSIX the command
 * leads its own process group and the group gets the signal; on Windows
 * taskkill walks the tree.
 */
function signalTree(child: ChildProcess, signal: NodeJS.Signals): void {
  if (!child.pid) return
  if (platform === 'win32') {
    spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true })
    return
  }
  try {
    process.kill(-child.pid, signal)
  } catch {
    /* the group is already gone */
  }
}

/**
 * Sessions already told that the network is not enforced, keyed by their
 * overlay — one per session. Once per app lifetime meant only the first run
 * ever heard it.
 */
const toldAboutNetwork = new WeakSet<object>()

function tellAboutNetwork(ctx: ToolContext): void {
  if (toldAboutNetwork.has(ctx.overlay)) return
  toldAboutNetwork.add(ctx.overlay)
  const notice = networkNotice(platform)
  ctx.log('info', notice.text, notice.detail, 'warn')
}

async function runCommandTool(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const command = String(args.command ?? '').trim()
  const decision = checkCommand(command, ctx.perms, ctx.projectRoot, {
    secrets: () => secretsIn(ctx.projectRoot),
    realpath: realLocation,
    unreviewed: ctx.pendingEdits.some((e) => !e.applied || ctx.perms.writeFiles === 'always'),
    gitRuns: () => gitRunsProgram(ctx.projectRoot)
  })
  if (!decision.allowed) {
    ctx.log('error', `blocked: ${command}`, decision.reason, 'error')
    return { ok: false, output: decision.reason }
  }
  if (decision.needsApproval) {
    const approved = await ctx.requestApproval('command', command, String(args.reason ?? decision.reason))
    if (!approved) {
      ctx.log('error', `declined: ${command}`, undefined, 'warn')
      return { ok: false, output: 'You declined that command' }
    }
  }

  ctx.log('bash', command)
  // Startup does not wait for this, so the first command of a session might.
  await applyShellPath()
  const networkAccess = ctx.perms.networkAccess
  const launch = launchFor(command, {
    networkAccess,
    platform,
    sandboxExec: networkAccess ? null : workingSandboxExec(),
    env: process.env
  })
  if (launch.network === 'environment-only') tellAboutNetwork(ctx)

  // Edits waiting for review are not on the disk, so a command run against
  // the project would test code the agent never wrote (checkup A2). It runs in
  // a scratch copy that has them instead.
  const waiting = ctx.perms.writeFiles === 'always' ? [] : ctx.pendingEdits.filter((e) => !e.applied)
  let scratch: ShadowWorkspace | null = null
  let note = ''
  if (waiting.length) {
    const workspace = ctx.workspace?.() ?? null
    if (workspace) {
      try {
        await workspace.sync(stagedFiles(ctx, waiting))
        scratch = workspace
      } catch (err) {
        const reason = err instanceof WorkspaceUnavailable ? err.message : `the copy failed: ${(err as Error).message}`
        ctx.log('info', 'Ran the command against the files on disk', `No scratch copy with the staged edits: ${reason}.`, 'warn')
        note = notOnDisk(ctx, waiting, reason)
      }
    } else {
      note = notOnDisk(ctx, waiting)
    }
  }

  const timeoutMs = ctx.perms.commandTimeoutMs
  const cwd = scratch?.root ?? ctx.projectRoot
  const result = await new Promise<ToolResult>((resolvePromise) => {
    let stdout = ''
    let stderr = ''
    let stopped: 'timeout' | 'cancelled' | null = null
    let settled = false
    const timers: NodeJS.Timeout[] = []

    const child = spawn(launch.file, launch.args, {
      cwd,
      env: launch.env,
      shell: launch.shell,
      // Its own process group, so stopping it reaches everything it started.
      detached: platform !== 'win32',
      // Nothing can answer a prompt, so nothing should sit waiting for one.
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true
    })
    child.stdout?.on('data', (chunk: Buffer) => {
      if (stdout.length < MAX_OUTPUT) stdout += chunk.toString()
    })
    child.stderr?.on('data', (chunk: Buffer) => {
      if (stderr.length < MAX_OUTPUT) stderr += chunk.toString()
    })

    const finish = (code: number | null, spawnError?: Error): void => {
      if (settled) return
      settled = true
      timers.forEach(clearTimeout)
      ctx.signal.removeEventListener('abort', onAbort)
      // Whatever it left running in the background ends with it.
      if (!stopped && platform !== 'win32') signalTree(child, 'SIGTERM')
      child.stdout?.destroy()
      child.stderr?.destroy()

      const out = `${stdout}${stderr}`.trim()
      // The model's share is cut to the context window by the loop; this only
      // bounds what is held. Head and tail, because a failing test run puts
      // the failure and the summary at the end, which a head-only cut lost.
      const trimmed = clipMiddle(out, 60_000)
      if (out) ctx.log('output', out.split('\n').slice(0, 6).join('\n'), clipMiddle(out, 8000))

      if (spawnError) resolvePromise({ ok: false, output: `Could not start the command: ${spawnError.message}` })
      else if (stopped === 'timeout') {
        resolvePromise({
          ok: false,
          output: `Timed out after ${Math.round(timeoutMs / 1000)}s — it and everything it started were stopped.${trimmed ? `\n${trimmed}` : ''}`
        })
      } else if (stopped === 'cancelled') resolvePromise({ ok: false, output: 'Cancelled' })
      else if (code !== 0 && launch.network === 'sandboxed' && sandboxFailed(stderr)) {
        // The sandbox, not the command, failed — the command never ran.
        // Later commands go without it, and the log says what that means.
        forgetSandboxExec()
        tellAboutNetwork(ctx)
        resolvePromise({
          ok: false,
          output: `The network sandbox would not start, so the command did not run. Run it again: it will run without the sandbox, with network access only discouraged.\n${trimmed}`
        })
      } else if (code !== 0) resolvePromise({ ok: false, output: `Exit ${code ?? 1}\n${trimmed}` })
      else resolvePromise({ ok: true, output: trimmed || '(no output)' })
    }

    const stop = (why: 'timeout' | 'cancelled'): void => {
      if (stopped || settled) return
      stopped = why
      signalTree(child, 'SIGTERM')
      timers.push(setTimeout(() => signalTree(child, 'SIGKILL'), KILL_GRACE_MS))
      // Something that left the group and kept our pipes open would hold
      // 'close' back for good; the answer cannot wait on it.
      timers.push(setTimeout(() => finish(null), KILL_GRACE_MS + 1000))
    }
    const onAbort = (): void => stop('cancelled')

    child.on('error', (err) => finish(null, err))
    child.on('close', (code) => finish(code))
    timers.push(setTimeout(() => stop('timeout'), timeoutMs))
    if (ctx.signal.aborted) stop('cancelled')
    else ctx.signal.addEventListener('abort', onAbort, { once: true })
  })

  if (!scratch) return note ? { ...result, output: `${result.output}\n\n${note}` } : result
  // Paths in the output name the copy; the agent works with the project's.
  const output = inProjectTerms(result.output, scratch.root, ctx.projectRoot)
  const carried = await carryBack(ctx, scratch)
  return {
    ...result,
    output: [
      output,
      '',
      `[This ran in a scratch copy of the project with your ${waiting.length} staged edit${waiting.length === 1 ? '' : 's'} applied. ` +
        'The project itself stays as it is until the user accepts them.]',
      ...carried.lines
    ].join('\n'),
    files: carried.files,
    editIds: carried.editIds
  }
}

/** The staged text of each waiting edit inside the project, by relative path. */
function stagedFiles(ctx: ToolContext, edits: PendingEdit[]): Map<string, string> {
  const out = new Map<string, string>()
  const root = realLocation(ctx.projectRoot)
  for (const edit of edits) {
    // Where the file really is: an edit named through a link (a workspace
    // package under node_modules) belongs to the sources it links to.
    const r = relative(root, realLocation(edit.absPath))
    if (!r || r.startsWith('..') || isAbsolute(r)) continue
    out.set(r.split(sep).join('/'), edit.newText)
  }
  return out
}

/** What the model is told when a command could not see the staged edits. */
function notOnDisk(ctx: ToolContext, edits: PendingEdit[], reason?: string): string {
  const names = edits.slice(0, 8).map((e) => rel(ctx, e.absPath))
  const more = edits.length > names.length ? ` and ${edits.length - names.length} more` : ''
  return (
    `[Note: ${edits.length} staged edit${edits.length === 1 ? ' is' : 's are'} not on disk yet (${names.join(', ')}${more}), ` +
    'and this command ran against the files as they are on disk — it did not see those edits. ' +
    `They land when the user accepts them.${reason ? ` No scratch copy with the edits was possible: ${reason}.` : ''}]`
  )
}

function inProjectTerms(text: string, copy: string, project: string): string {
  // The resolved path first: on macOS the copy sits under /var/folders, which
  // resolves to /private/var/folders, and replacing the shorter one first left
  // "/private" glued to the front of the project path.
  let out = text
  try {
    const real = realpathSync.native(copy)
    if (real !== copy) out = out.split(real).join(project)
  } catch {
    /* gone already */
  }
  return out.split(copy).join(project)
}

/** At most this many of a command's file changes become staged edits at once. */
const MAX_CARRIED = 40
/** Larger than this, a changed file is not turned into a staged edit. */
const MAX_CARRIED_BYTES = 1024 * 1024

/** Build trees, by folder name, for a copy that has no repository to ask. */
function looksLikeOutput(relPath: string): boolean {
  return relPath.split('/').slice(0, -1).some((part) => IGNORED_DIRS.has(part))
}

/**
 * What a command changed in the scratch copy, brought back as staged edits.
 *
 * Review mode means nothing lands in the project without the user's say-so,
 * and that has to hold for a formatter or `npm install` as much as for
 * edit_file. So a text file the command created or rewrote becomes a staged
 * edit like any other. Ignored files — build output, caches — stay in the
 * copy, where the next command can use them. What cannot be staged (binary,
 * very large, a deletion) is named, and the copy is set back before the next
 * command.
 */
async function carryBack(
  ctx: ToolContext,
  scratch: ShadowWorkspace
): Promise<{ lines: string[]; files: NonNullable<ToolResult['files']>; editIds: string[] }> {
  const changes = await scratch.changes()
  const files: NonNullable<ToolResult['files']> = []
  const editIds: string[] = []
  if (!changes.length) return { lines: [], files, editIds }

  const ignored = await scratch.ignored(
    changes.filter((c) => c.kind !== 'deleted').map((c) => c.path),
    looksLikeOutput
  )
  const keep: string[] = []
  const notCarried: string[] = []
  const discard: string[] = []
  const deleted: string[] = []

  for (const change of changes) {
    if (change.kind === 'deleted') {
      deleted.push(change.path)
      continue
    }
    if (ignored.has(change.path)) {
      keep.push(change.path)
      continue
    }
    if (files.length >= MAX_CARRIED) {
      notCarried.push(`${change.path} (too many changes at once)`)
      discard.push(change.path)
      continue
    }
    const absPath = join(ctx.projectRoot, ...change.path.split('/'))
    const decision = writeDecision(ctx, absPath)
    if (!decision.allowed) {
      notCarried.push(`${change.path} (${decision.reason})`)
      discard.push(change.path)
      continue
    }
    const bytes = scratch.read(change.path)
    const text = bytes && bytes.length <= MAX_CARRIED_BYTES ? utf8Text(bytes) : null
    if (text === null) {
      notCarried.push(`${change.path} (${bytes && bytes.length > MAX_CARRIED_BYTES ? 'too large' : 'not a UTF-8 text file'})`)
      discard.push(change.path)
      continue
    }
    const current = currentRead(ctx, absPath)
    const unfit = current.kind === 'missing' ? null : notWritable(change.path, current)
    if (unfit) {
      notCarried.push(`${change.path} (in the project it is not a UTF-8 text file)`)
      discard.push(change.path)
      continue
    }
    const before = current.kind === 'text' ? current.text : ''
    keep.push(change.path)
    if (before === text) continue
    const { edit, added, removed } = stageEdit(ctx, absPath, before, text)
    files.push({ path: change.path, added, removed })
    if (edit && !editIds.includes(edit.id)) editIds.push(edit.id)
    ctx.log('edit', change.path, `+${added} −${removed} (from the command)`)
  }
  await scratch.keep(keep)
  await scratch.discard(discard)

  const lines: string[] = []
  if (files.length) {
    lines.push(
      `Files this command changed, now staged for review like your own edits: ${files.map((f) => `${f.path} (+${f.added} −${f.removed})`).join(', ')}`
    )
  }
  if (notCarried.length) {
    lines.push(
      `Changed by the command but not carried over to the project (and reset in the copy before the next command): ${notCarried.join(', ')}`
    )
  }
  if (deleted.length) {
    lines.push(
      `Deleted by the command in the copy only — deletions are not carried over, and the project still has: ${deleted.slice(0, 20).join(', ')}${deleted.length > 20 ? ` and ${deleted.length - 20} more` : ''}`
    )
  }
  return { lines, files, editIds }
}

/** The text of a buffer that is valid UTF-8 and not binary, else null. */
function utf8Text(bytes: Buffer): string | null {
  if (bytes.includes(0)) return null
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return null
  }
}

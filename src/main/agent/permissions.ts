import { resolve, relative, isAbsolute } from 'node:path'
import { homedir } from 'node:os'
import type { AgentPermissions } from '@shared/types'
import { parseShell, programName, type Dialect, type SimpleCommand } from './shellWords'

export interface Decision {
  allowed: boolean
  needsApproval: boolean
  reason: string
}

/**
 * Paths that hold secrets rather than code. `.env` has a whole family —
 * `.env.local`, `.env.production` — and matching the bare name missed every one
 * of them. `.env.example` is the documented exception: it carries variable
 * names, not values.
 *
 * Private keys are named, not guessed: `id_[a-z0-9_]+` also matched
 * `src/id_generator/` and hid it from search, while `.git-credentials`,
 * shell histories, Docker and kube configs, Terraform variables and
 * `credentials.json` were readable with no prompt at all.
 */
const SECRET_PATH = new RegExp(
  String.raw`(^|/)(` +
    [
      String.raw`\.env(\.[^/]*)?`,
      String.raw`\.git`,
      String.raw`\.git-credentials`,
      String.raw`\.ssh`,
      String.raw`\.aws`,
      String.raw`\.gnupg`,
      String.raw`\.kube`,
      String.raw`\.npmrc`,
      String.raw`\.netrc`,
      String.raw`\.pypirc`,
      String.raw`\.pgpass`,
      String.raw`\.my\.cnf`,
      String.raw`\.htpasswd`,
      String.raw`\.[a-z]*_history`,
      String.raw`\.docker/config\.json`,
      String.raw`credentials(\.json)?`,
      String.raw`id_(rsa|dsa|ecdsa|ed25519)(_sk)?`,
      String.raw`[^/]+\.(pem|key|p12|pfx|keystore|jks|ppk|tfvars|tfstate)`
    ].join('|') +
    String.raw`)(/|$)`,
  'i'
)

/** The project-relative form of `absPath`, which is what every guard matches against. */
export function relativeToProject(absPath: string, projectRoot: string): string {
  return relative(resolve(projectRoot), resolve(absPath))
}

/** True for a project-relative path that should not be read or written casually. */
export function isSecretPath(relPath: string): boolean {
  const normalised = relPath.split('\\').join('/')
  if (/(^|\/)\.env\.example$/i.test(normalised)) return false
  return SECRET_PATH.test(normalised)
}

/* ---------------------------------------------------------- reading commands */

/** Prefixes that run the command after them. */
const WRAPPERS = new Set(['sudo', 'doas', 'env', 'nice', 'ionice', 'time', 'command', 'nohup', 'exec', 'builtin', 'stdbuf', 'timeout'])
const SHELLS = new Set(['sh', 'bash', 'zsh', 'dash', 'ksh', 'fish', 'ash', 'csh', 'tcsh'])
const INTERPRETERS = new Set([...SHELLS, 'perl', 'ruby', 'node', 'php', 'pwsh', 'powershell', 'iex', 'invoke-expression'])
const DOWNLOADERS = new Set(['curl', 'wget', 'iwr', 'irm', 'invoke-webrequest', 'invoke-restmethod'])

/** True for `python`, `python3`, `python3.12`. */
function isInterpreter(program: string): boolean {
  return INTERPRETERS.has(program) || /^python[0-9.]*$/.test(program)
}

/** argv without the wrappers in front of the real program: `sudo env X=1 rm` is `rm`. */
function unwrap(argv: string[]): string[] {
  let at = 0
  while (at < argv.length) {
    const program = programName(argv[at])
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(argv[at])) {
      at++
      continue
    }
    if (!WRAPPERS.has(program)) break
    at++
    // Options of the wrapper itself (`sudo -u root`, `nice -n 5`, `timeout 10`).
    while (at < argv.length && (argv[at].startsWith('-') || /^\d+[smhd]?$/.test(argv[at]))) {
      const opt = argv[at]
      at++
      if (/^-(u|g|n|c)$/.test(opt) && at < argv.length) at++
    }
  }
  return argv.slice(at)
}

/**
 * Every command a line runs, including the ones hidden inside another:
 * `sh -c '…'`, `bash -lc '…'`, `cmd /c …`, `powershell -Command …`, `eval …`,
 * `find … -exec … ;` and `xargs …`. A rule that only read the outer word
 * would let `sh -c 'rm -rf ~'` straight through.
 */
function allCommands(command: string, dialect: Dialect, depth = 0): SimpleCommand[] {
  const parsed = parseShell(command, dialect)
  const out: SimpleCommand[] = []
  for (const c of parsed.commands) {
    const argv = unwrap(c.argv)
    out.push({ ...c, argv })
    if (depth > 3) continue
    for (const inner of innerCommands(argv)) out.push(...allCommands(inner.text, inner.dialect, depth + 1))
  }
  return out
}

function innerCommands(argv: string[]): { text: string; dialect: Dialect }[] {
  const program = programName(argv[0])
  const args = argv.slice(1)
  const found: { text: string; dialect: Dialect }[] = []
  if (SHELLS.has(program)) {
    const c = args.findIndex((a) => /^-[a-zA-Z]*c[a-zA-Z]*$/.test(a))
    if (c >= 0 && args[c + 1] !== undefined) found.push({ text: args[c + 1], dialect: 'posix' })
  } else if (program === 'eval') {
    found.push({ text: args.join(' '), dialect: 'posix' })
  } else if (program === 'cmd') {
    const c = args.findIndex((a) => /^\/[ck]$/i.test(a))
    if (c >= 0) found.push({ text: args.slice(c + 1).join(' '), dialect: 'cmd' })
  } else if (program === 'powershell' || program === 'pwsh') {
    const c = args.findIndex((a) => /^-(c|command)$/i.test(a))
    if (c >= 0) found.push({ text: args.slice(c + 1).join(' '), dialect: 'posix' })
  } else if (program === 'find') {
    for (let i = 0; i < args.length; i++) {
      if (!/^-(exec|execdir|ok|okdir)$/.test(args[i])) continue
      const end = args.findIndex((a, j) => j > i && (a === ';' || a === '+'))
      found.push({ text: args.slice(i + 1, end === -1 ? undefined : end).map(quote).join(' '), dialect: 'posix' })
    }
  } else if (program === 'xargs') {
    let at = 0
    while (at < args.length && args[at].startsWith('-')) at++
    if (at < args.length) found.push({ text: args.slice(at).map(quote).join(' '), dialect: 'posix' })
  }
  return found
}

function quote(word: string): string {
  return /^[\w./~:=@%+,-]+$/.test(word) ? word : `'${word.replace(/'/g, `'\\''`)}'`
}

/* -------------------------------------------------------- the hard deny list */

/** Targets that mean "everything": `/`, `/*`, `~`, `$HOME`, a drive root, the user's profile. */
function isEverything(target: string): boolean {
  const t = target.replace(/\\/g, '/').replace(/\/?\*$/, '').replace(/\/+$/, '')
  const home = homedir().replace(/\\/g, '/').replace(/\/+$/, '')
  return (
    t === '' ||
    t === '~' ||
    /^\$\{?HOME\}?$/.test(t) ||
    t === home ||
    /^[a-z]:$/i.test(t) ||
    /^%(userprofile|homedrive|homepath|systemroot|systemdrive)%$/i.test(t) ||
    /^\$env:(userprofile|homedrive|systemroot)$/i.test(t)
  )
}

/** True when an option list carries `letter`, alone or bundled: `-r`, `-rf`, `-fR`. */
function hasShortFlag(args: string[], letters: RegExp): boolean {
  return args.some((a) => /^-[a-zA-Z]+$/.test(a) && letters.test(a.slice(1)))
}

/** Non-option arguments, honouring `--`. */
function operands(args: string[]): string[] {
  const dash = args.indexOf('--')
  if (dash >= 0) return [...args.slice(0, dash).filter((a) => !a.startsWith('-')), ...args.slice(dash + 1)]
  return args.filter((a) => !a.startsWith('-'))
}

/**
 * The machine-wreckers, read from the words of one command. Rules that ignore
 * every setting have to stay narrow: a deeper path like `/usr/local/lib` is not
 * in here, and the path check already sends those to an approval prompt.
 */
function wrecks(c: SimpleCommand): string | null {
  const program = programName(c.argv[0])
  const args = c.argv.slice(1)
  const lower = args.map((a) => a.toLowerCase())

  for (const r of c.redirects) {
    if (/^\/dev\/(sd|hd|nvme|disk|mmcblk|vd)/.test(r.target)) return 'writes straight to a disk device'
  }
  if (program === 'rm') {
    const recursive = hasShortFlag(args, /[rR]/) || args.includes('--recursive')
    if (recursive && operands(args).some(isEverything)) return 'deletes everything under / or your home folder'
  }
  if (program === 'find') {
    const start = args.slice(0, Math.max(0, args.findIndex((a) => a.startsWith('-') || a === '(' || a === '!')))
    const roots = args.some((a) => a.startsWith('-')) ? start : args
    if (args.includes('-delete') && roots.some(isEverything)) return 'deletes everything under / or your home folder'
  }
  if (program.startsWith('mkfs')) return 'formats a disk'
  if (program === 'dd' && args.some((a) => /^of=\/dev\//.test(a))) return 'writes straight to a disk device'
  if (['shutdown', 'reboot', 'halt', 'poweroff'].includes(program)) return 'shuts the machine down'
  if ((program === 'chmod' || program === 'chown') && hasShortFlag(args, /R/) && operands(args).some((a) => a === '/')) {
    return 'changes permissions on the whole disk'
  }
  if (program === 'git') {
    // Global options may stand between `git` and the subcommand: `-c x=y`, `-C dir`.
    let at = 0
    while (at < args.length && args[at].startsWith('-')) at += /^-(c|C)$/.test(args[at]) ? 2 : 1
    if (args[at] === 'push') {
      const rest = args.slice(at + 1)
      const force =
        hasShortFlag(rest, /f/) ||
        rest.some((a) => /^--force(=|$)/.test(a)) ||
        rest.some((a) => a.startsWith('+') && a.length > 1)
      if (force) return 'force-pushes over published history'
    }
  }
  // Windows, through cmd.exe or PowerShell.
  if ((program === 'rd' || program === 'rmdir') && lower.includes('/s') && args.some((a) => /^[a-z]:\\?$/i.test(a) || isEverything(a))) {
    return 'deletes everything on a drive or in your profile'
  }
  if ((program === 'del' || program === 'erase') && lower.includes('/s') && args.some((a) => /^[a-z]:\\?\*?(\.\*)?$/i.test(a) || /^\\\*?$/.test(a) || isEverything(a))) {
    return 'deletes everything on a drive or in your profile'
  }
  if (program === 'format' && args.some((a) => /^[a-z]:$/i.test(a))) return 'formats a disk'
  if (program === 'diskpart' || program === 'format-volume' || program === 'clear-disk' || program === 'initialize-disk') {
    return 'formats or repartitions a disk'
  }
  if (program === 'cipher' && lower.some((a) => a.startsWith('/w'))) return 'wipes free space on a disk'
  if (['remove-item', 'ri', 'rm', 'del', 'erase', 'rd', 'rmdir'].includes(program) && lower.some((a) => /^-r(e(c(u(r(s(e)?)?)?)?)?)?$/.test(a))) {
    const paths = args.filter((a) => !a.startsWith('-'))
    if (paths.some((a) => /^[a-z]:\\?\*?$/i.test(a) || isEverything(a))) return 'deletes everything on a drive or in your profile'
  }
  return null
}

/** Pipes a download into an interpreter, or saves it and runs it right after. */
function runsDownload(commands: SimpleCommand[]): string | null {
  const saved = new Set<string>()
  for (let i = 0; i < commands.length; i++) {
    const c = commands[i]
    const program = programName(c.argv[0])
    const prev = commands[i - 1]
    if (prev && prev.next === '|' && isInterpreter(program) && DOWNLOADERS.has(programName(prev.argv[0]))) {
      return 'runs a script straight from the internet'
    }
    if (DOWNLOADERS.has(program)) {
      for (let j = 1; j < c.argv.length - 1; j++) {
        if (/^(-o|--output|-O|--output-document|-OutFile)$/i.test(c.argv[j])) saved.add(c.argv[j + 1].replace(/^\.\//, ''))
      }
      for (const r of c.redirects) if (r.op.endsWith('>')) saved.add(r.target.replace(/^\.\//, ''))
    }
    const runs = isInterpreter(program) ? c.argv.slice(1).find((a) => !a.startsWith('-')) : c.argv[0]
    if (runs && saved.has(runs.replace(/^\.\//, ''))) return 'runs a script straight from the internet'
  }
  return null
}

/** Fork bombs have no words to read; this one is matched as written. */
const FORK_BOMB = /:\(\)\s*\{.*\};\s*:/

function hardDeny(command: string): string | null {
  if (FORK_BOMB.test(command)) return 'is a fork bomb'
  // Read the line both ways: a cmd.exe line through POSIX rules can hide a
  // `&`, and a POSIX line through cmd rules can hide quoting.
  for (const dialect of ['posix', 'cmd'] as const) {
    const commands = allCommands(command, dialect)
    for (const c of commands) {
      const why = wrecks(c)
      if (why) return why
    }
    const download = runsDownload(commands)
    if (download) return download
  }
  return null
}

/* ----------------------------------------------------------- the user's lists */

/**
 * True when `entry` names the start of `argv`, word by word. The last word may
 * be a prefix of the argument (`dd if=` matches `dd if=/dev/zero`). Matching
 * words rather than characters is what keeps `sudo` from blocking
 * `grep -rn sudoers` and `dd if=` from blocking `grep "add if="`.
 */
function startsWithWords(argv: string[], words: string[]): boolean {
  if (!words.length || argv.length < words.length) return false
  return words.every((w, i) => {
    const a = i === 0 ? programName(argv[0]) : argv[i]
    const want = i === 0 ? programName(w) : w
    return i === words.length - 1 && want.endsWith('=') ? a.startsWith(want) : a === want
  })
}

function matchesDenyEntry(entry: string, command: string, commands: SimpleCommand[]): boolean {
  // An entry that is not made of words (`:(){`) is matched as written.
  if (!/^[\w\s./~$=|:+-]+$/.test(entry)) return command.includes(entry)
  const stages = entry.split('|').map((s) => parseShell(s.trim()).commands[0]?.argv ?? [])
  if (stages.some((s) => !s.length)) return command.includes(entry)
  if (stages.length === 1) return commands.some((c) => startsWithWords(c.argv, stages[0]))
  // `curl | sh`: consecutive commands of one pipeline.
  return commands.some((_, i) =>
    stages.every((words, k) => {
      const c = commands[i + k]
      return Boolean(c) && startsWithWords(c.argv, words) && (k === stages.length - 1 || c.next === '|')
    })
  )
}

/* ------------------------------------------------------------ path arguments */

/** Paths named by a command — its arguments and redirect targets — with `~`, `$HOME` and `%USERPROFILE%` expanded. */
function pathArguments(commands: SimpleCommand[]): string[] {
  const home = homedir()
  const words = commands.flatMap((c) => [...c.argv.slice(1), ...c.redirects.map((r) => r.target)])
  return words.filter(Boolean).map((token) =>
    token
      .replace(/^~(?=[\\/]|$)/, home)
      .replace(/\$\{HOME\}/g, home)
      .replace(/\$HOME\b/g, home)
      .replace(/%USERPROFILE%/gi, home)
      .replace(/\$env:USERPROFILE/gi, home)
  )
}

/** True for a project-relative path that climbs out of the project. */
function isOutside(rel: string): boolean {
  return isAbsolute(rel) || rel.split(/[\\/]/)[0] === '..'
}

/**
 * True for a token that names a place outside `projectRoot` rather than inside it.
 *
 * Every token is resolved, not only the ones that start with `/` or `../`:
 * `src/../../../etc` starts inside and ends outside, and used to pass. A word
 * that is not a path resolves to somewhere inside the project, which is the
 * right answer for it. `realpath` follows symlinks, so a link in the project
 * that points out of it counts as out.
 */
function leavesProject(token: string, projectRoot: string, realpath: (path: string) => string): boolean {
  const root = realpath(resolve(projectRoot))
  return isOutside(relative(root, realpath(resolve(projectRoot, token))))
}

/** File names that stand for every kind of credential `isSecretPath` knows. */
const SECRET_SAMPLES = [
  '.env', '.env.local', '.env.production', '.npmrc', '.netrc', '.pypirc', '.git', '.ssh', '.aws', '.gnupg',
  'id_rsa', 'id_ed25519', 'server.pem', 'server.key', 'cert.p12', 'cert.pfx', 'release.keystore',
  '.git-credentials', '.bash_history', '.kube', 'prod.tfvars', 'credentials.json', '.pgpass'
]

function globSegment(segment: string): RegExp | null {
  if (!/[*?[{]/.test(segment)) return null
  let out = ''
  for (let i = 0; i < segment.length; i++) {
    const c = segment[i]
    if (c === '*') out += '.*'
    else if (c === '?') out += '.'
    else if (c === '[') {
      const end = segment.indexOf(']', i + 1)
      if (end === -1) out += '\\['
      else {
        out += `[${segment.slice(i + 1, end).replace(/^!/, '^').replace(/\\/g, '\\\\')}]`
        i = end
      }
    } else if (c === '{') {
      const end = segment.indexOf('}', i + 1)
      if (end === -1) out += '\\{'
      else {
        out += `(${segment
          .slice(i + 1, end)
          .split(',')
          .map((part) => part.replace(/[.+^$()|\\]/g, '\\$&'))
          .join('|')})`
        i = end
      }
    } else out += c.replace(/[.+^$()|\\]/g, '\\$&')
  }
  try {
    return new RegExp(`^${out}$`, 'i')
  } catch {
    // A pattern this cannot read is one it cannot vouch for.
    return /^/
  }
}

/**
 * True for a glob the shell could expand into a credentials file.
 *
 * A literal `.env` was already caught; `.e*`, `*.pem` or `{.env,x}` were not,
 * and the shell expands them before the command ever sees a name. Dot files are
 * matched too — `find -name` and `dotglob` both reach them.
 */
function couldMatchSecret(token: string): boolean {
  return token.split(/[\\/]/).some((segment) => {
    const re = globSegment(segment)
    return re !== null && SECRET_SAMPLES.some((name) => re.test(name))
  })
}

const SEARCHERS = new Set(['grep', 'egrep', 'fgrep', 'ggrep'])
/** Search tools that walk the whole tree by default. */
const WALKERS = new Set(['rg', 'ripgrep', 'ag', 'ack', 'ack-grep', 'pt'])

/**
 * Names the command when it reads file contents across the whole tree, or null.
 *
 * `grep -r API_KEY .` is on the default allow list, and reads `.env` along with
 * everything else — no single argument names the file, so the path rules never
 * saw it. The tree is the argument.
 */
function recursiveRead(c: SimpleCommand): string | null {
  const program = programName(c.argv[0])
  const args = c.argv.slice(1)
  if (SEARCHERS.has(program)) {
    const recursive = args.some(
      (a) =>
        /^-[a-zA-Z]*[rR][a-zA-Z]*$/.test(a) ||
        a === '--recursive' ||
        a === '--dereference-recursive' ||
        a === '--directories=recurse'
    )
    return recursive ? `${program} -r` : null
  }
  if (WALKERS.has(program)) return program
  if (program === 'find' && args.some((a) => /^-(exec|execdir|ok|okdir)$/.test(a))) return 'find -exec'
  return null
}

/**
 * Names a flag that makes a read-only command run another program or write a
 * file, or null.
 *
 * An allow-list entry is a prefix, so `rg` clears every flag rg has — and
 * `rg --pre rm x` hands every file in the project to `rm`, which deleted a whole
 * test project without a prompt. `git diff --output=src/a.ts` overwrites a file
 * the review panel never sees. Such a command is a different command from the
 * one the entry was meant for, so it asks.
 */
function hiddenEffect(c: SimpleCommand): string | null {
  const program = programName(c.argv[0])
  const args = c.argv.slice(1)
  if (WALKERS.has(program)) {
    const flag = args.find((a) => /^--(pre|hostname-bin)(=|$)/.test(a))
    if (flag) return `${program} ${flag.split('=')[0]} runs another program on the project's files`
  }
  if (program === 'find' && args.includes('-delete')) return 'find -delete removes files'
  if (program === 'git') {
    const flag = args.find((a) => /^--(output|ext-diff|textconv)(=|$)/.test(a))
    if (flag) return `git ${flag.split('=')[0]} writes a file or runs an external program`
  }
  return null
}

/**
 * Why a command cannot be waved through on a prefix match alone, or null.
 *
 * `checkRead` holds a secrets file to an approval even when reading is on, and
 * blocks paths outside the project when `workspaceOnly` is set — but it only
 * ever saw the file tools. `cat`, `grep`, `rg` and `ls` ship on the default
 * allow list, so `cat ~/.ssh/id_rsa` ran with no prompt at all and put the
 * contents straight into the transcript. The command guard has to answer to the
 * same two rules, or they only bind half the ways in.
 */
function sensitiveArgument(
  commands: SimpleCommand[],
  perms: AgentPermissions,
  projectRoot: string,
  context: CommandContext
): string | null {
  const realpath = context.realpath ?? ((path: string) => path)
  for (const raw of pathArguments(commands)) {
    // `--file=/etc/passwd` names a path as surely as `/etc/passwd` does.
    const token = raw.startsWith('-') && raw.includes('=') ? raw.slice(raw.indexOf('=') + 1) : raw
    if (!token) continue
    if (isSecretPath(token)) return `“${token}” usually holds credentials`
    if (couldMatchSecret(token)) return `“${token}” can expand to a file that holds credentials`
    if (perms.workspaceOnly && leavesProject(token, projectRoot, realpath)) {
      return `“${token}” is outside the open project — “workspace only” is on`
    }
  }

  for (const c of commands) {
    const walker = recursiveRead(c)
    if (!walker) continue
    const secrets = context.secrets?.()
    if (!secrets) return `${walker} reads every file under it, and the tree could not be checked for credentials`
    if (secrets.length) {
      const more = secrets.length > 1 ? ` and ${secrets.length - 1} more` : ''
      return `${walker} reads every file under it — including “${secrets[0]}”${more}, which usually holds credentials`
    }
  }
  return null
}

const READING_PROGRAMS = new Set([...SEARCHERS, 'rg', 'ripgrep', 'ls', 'cat', 'head', 'tail', 'wc', 'pwd', 'file', 'stat', 'dir', 'type', 'findstr'])
const READING_GIT = new Set(['status', 'diff', 'log', 'show', 'rev-parse', 'ls-files', 'blame'])

/**
 * True for a command that only looks at files. Everything else — a test
 * runner, a build, an interpreter — runs code from the project, and with it
 * whatever the agent has just written there.
 */
function onlyReads(c: SimpleCommand): boolean {
  const program = programName(c.argv[0])
  if (program === 'git') return READING_GIT.has(c.argv[1] ?? '')
  return READING_PROGRAMS.has(program)
}

/** What a command check can know about the project beyond its path. */
export interface CommandContext {
  /**
   * Project-relative paths that usually hold credentials, found in the tree.
   * Asked for only when a command reads the whole tree; left out, the answer
   * is "possibly", and such a command asks first.
   */
  secrets?: () => string[]
  /** Resolves symlinks, so a link inside the project cannot lead a command out of it. */
  realpath?: (path: string) => string
  /** True while the project — or the copy the command runs in — holds edits nobody has looked at. */
  unreviewed?: boolean
  /** Names the program the repository's own git config would start on a reading command, if any. */
  gitRuns?: () => string | null
  /** The platform whose shell runs the command; defaults to this one. */
  platform?: NodeJS.Platform
}

export function checkCommand(
  command: string,
  perms: AgentPermissions,
  projectRoot: string,
  context: CommandContext = {}
): Decision {
  const cmd = command.trim()
  if (!cmd) return { allowed: false, needsApproval: false, reason: 'Empty command' }

  const wrecker = hardDeny(cmd)
  if (wrecker) return { allowed: false, needsApproval: false, reason: `Blocked: this command ${wrecker}` }

  // Agent commands run through cmd.exe on Windows and /bin/sh elsewhere.
  const dialect: Dialect = (context.platform ?? process.platform) === 'win32' ? 'cmd' : 'posix'
  const parsed = parseShell(cmd, dialect)
  const commands = allCommands(cmd, dialect)

  for (const deny of perms.denyList) {
    const entry = deny.trim()
    // Against the words as typed too: `sudo` is a wrapper the rules look past,
    // but an entry that names it means it.
    if (entry && matchesDenyEntry(entry, cmd, [...parsed.commands, ...commands])) {
      return { allowed: false, needsApproval: false, reason: `Blocked by your deny list (“${entry}”)` }
    }
  }
  if (perms.runCommands === 'never') {
    return { allowed: false, needsApproval: false, reason: 'Running commands is switched off in Agent permissions' }
  }

  // Neither "run everything" nor the allow list clears a command that reaches
  // for credentials or out of the project. Reading a secret is a separate
  // decision from running a command, and `checkRead` already treats it that way.
  const sensitive = sensitiveArgument(commands, perms, projectRoot, context)
  if (sensitive) return { allowed: true, needsApproval: true, reason: sensitive }

  if (perms.runCommands === 'always') {
    return { allowed: true, needsApproval: false, reason: 'Allowed — commands run without asking' }
  }

  // An allow-list entry only clears the one simple command it names: nothing
  // chained behind it, no redirect, nothing the parser could not see through.
  // `npm test; rm -rf ~` starts with an allowed command but is not one.
  const only = parsed.commands.length === 1 && !parsed.opaque ? parsed.commands[0] : null
  if (only && !only.redirects.length) {
    for (const allow of perms.allowList) {
      const words = parseShell(allow.trim()).commands[0]?.argv ?? []
      if (!words.length || !startsWithWords(only.argv, words)) continue
      // `grep` clears the system's grep, not a file of that name in the project.
      if (only.argv[0] !== words[0] && /[\\/]/.test(only.argv[0])) continue
      // A second command found inside this one — `find -exec`, `xargs`,
      // `sh -c` — is not what the entry cleared.
      const effect = commands.length > 1 ? `${programName(only.argv[0])} runs another command` : hiddenEffect(only)
      if (effect) return { allowed: true, needsApproval: true, reason: effect }
      // The list says "this command is fine", not "and so is any code it runs".
      if (context.unreviewed && !onlyReads(only)) {
        return { allowed: true, needsApproval: true, reason: 'This would run changes you have not accepted yet' }
      }
      if (programName(only.argv[0]) === 'git') {
        const starts = context.gitRuns?.()
        if (starts) return { allowed: true, needsApproval: true, reason: `This repository’s git config starts another program (${starts})` }
      }
      return { allowed: true, needsApproval: false, reason: `On your allow list (“${allow.trim()}”)` }
    }
  }
  return { allowed: true, needsApproval: true, reason: 'Needs your approval' }
}

export function checkWrite(absPath: string, projectRoot: string, perms: AgentPermissions): Decision {
  const rel = relativeToProject(absPath, projectRoot)
  const outside = isOutside(rel)

  if (perms.workspaceOnly && outside) {
    return { allowed: false, needsApproval: false, reason: 'Outside the open project — “workspace only” is on' }
  }
  if (perms.writeFiles === 'never') {
    return { allowed: false, needsApproval: false, reason: 'Writing files is switched off in Agent permissions' }
  }
  if (isSecretPath(rel)) {
    return { allowed: true, needsApproval: true, reason: 'Touching a secrets or git internal path' }
  }
  if (perms.writeFiles === 'always') {
    return { allowed: true, needsApproval: false, reason: 'Edits are applied directly' }
  }
  return { allowed: true, needsApproval: true, reason: 'Needs your approval' }
}

export function checkRead(absPath: string, projectRoot: string, perms: AgentPermissions): Decision {
  if (!perms.readFiles) {
    return { allowed: false, needsApproval: false, reason: 'Reading files is switched off in Agent permissions' }
  }
  const rel = relativeToProject(absPath, projectRoot)
  if (perms.workspaceOnly && isOutside(rel)) {
    return { allowed: false, needsApproval: false, reason: 'Outside the open project — “workspace only” is on' }
  }
  // Reading a secrets file is legitimate often enough to allow, but never
  // silently: the contents would otherwise land in the transcript unasked.
  if (isSecretPath(rel)) {
    return { allowed: true, needsApproval: true, reason: 'That file usually holds credentials' }
  }
  return { allowed: true, needsApproval: false, reason: 'Allowed' }
}

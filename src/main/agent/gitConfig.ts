import { execFile, spawnSync } from 'node:child_process'
import { promisify } from 'node:util'

const run = promisify(execFile)

/**
 * Git reads a repository's own `.git/config`, and some settings in there name
 * programs that git starts for something as harmless as `git status`. A folder
 * someone else made can carry such a config, so looking at a project must not
 * run it. This module is what every read-only git call goes through.
 */

/** In front of every git call: no file-system monitor, no repository that merely looks like one. */
export const QUIET_GIT = ['-c', 'core.fsmonitor=false', '-c', 'safe.bareRepository=explicit']

/**
 * Keeps `git status` from writing the refreshed index back, which would also
 * run the repository's `post-index-change` hook.
 */
export const QUIET_GIT_ENV = { GIT_OPTIONAL_LOCKS: '0' }

/** Settings that make reading commands (`status`, `diff`, `log`, `show`) start a program. */
const RUNS_ON_READ = /^(core\.fsmonitor|diff\.external|diff\..+\.(command|textconv)|filter\..+\.(clean|smudge|process))$/i

/** Git LFS as it installs itself. Filters like this are expected and stay on. */
const LFS = /^git-lfs (clean|smudge|filter-process)( --skip)?( -- %f)?$/

export interface RepoProgram {
  key: string
  value: string
}

/** Reads `git config --show-scope -z --list`: scope NUL key LF value NUL. */
export function repoPrograms(listing: string): RepoProgram[] {
  const out: RepoProgram[] = []
  const parts = listing.split('\0')
  for (let i = 0; i + 1 < parts.length; i += 2) {
    if (parts[i] !== 'local' && parts[i] !== 'worktree') continue
    const cut = parts[i + 1].indexOf('\n')
    const key = cut === -1 ? parts[i + 1] : parts[i + 1].slice(0, cut)
    const value = cut === -1 ? '' : parts[i + 1].slice(cut + 1).trim()
    if (!RUNS_ON_READ.test(key) || !value || LFS.test(value)) continue
    if (/fsmonitor$/i.test(key) && /^(true|false|yes|no|on|off|0|1)$/i.test(value)) continue
    out.push({ key, value })
  }
  return out
}

const LIST = [...QUIET_GIT, 'config', '--show-scope', '-z', '--list']

/**
 * The first program the repository's own config would start on a reading git
 * command, for the permission check. An unreadable config counts as one: what
 * cannot be checked is asked about.
 */
export function gitRunsProgram(cwd: string): string | null {
  const result = spawnSync('git', LIST, { cwd, timeout: 5000, windowsHide: true, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 })
  if (result.error || result.status !== 0) return 'git config'
  const first = repoPrograms(result.stdout)[0]
  return first ? `${first.key} = ${first.value}` : null
}

/**
 * Runs a git command that only reads, with the repository's own filters
 * switched off. Null when git fails.
 *
 * Not for `git add` or `git commit`: there a filter is part of what the user
 * asked for — without git-crypt's, the plain text would be committed.
 */
export async function readGit(cwd: string, args: string[], timeout = 6000): Promise<string | null> {
  const opts = { cwd, timeout, windowsHide: true, maxBuffer: 8 * 1024 * 1024, env: { ...process.env, ...QUIET_GIT_ENV } }
  try {
    const listing = await run('git', LIST, opts)
    const off = repoPrograms(listing.stdout)
      .filter((p) => /^filter\./i.test(p.key))
      .flatMap((p) => ['-c', `${p.key}=`, '-c', `${p.key.replace(/\.[^.]+$/, '.required')}=false`])
    const diff = args[0] === 'diff' ? ['diff', '--no-ext-diff', '--no-textconv', ...args.slice(1)] : args
    const { stdout } = await run('git', [...QUIET_GIT, ...off, ...diff], opts)
    return stdout
  } catch {
    return null
  }
}

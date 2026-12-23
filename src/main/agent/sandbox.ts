import { spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { QUIET_GIT_ENV } from './gitConfig'

/**
 * How an agent command is started: through which shell, with what environment,
 * and — when network access is off — inside what.
 *
 * "Network access for commands: off" used to set `NO_PROXY=*`, which means
 * "bypass every proxy" and so, if anything, made a direct connection more
 * likely. Nothing was blocked. On macOS the system sandbox can actually refuse
 * outbound connections, so it does; elsewhere there is no sandbox an app can
 * count on, and the environment is the most there is: proxies that point at a
 * port nobody listens on, and package managers told to stay offline.
 *
 * The launch is a pure function of its inputs so it can be tested; whether
 * `sandbox-exec` works on this machine is probed once, separately.
 */

/**
 * Everything outbound is refused except loopback, so a test suite that talks to
 * a server it started itself still works. DNS goes through a local socket and
 * still resolves; connecting to what it resolves to does not.
 */
export const NO_NETWORK_PROFILE =
  '(version 1)(allow default)(deny network-outbound (remote ip "*:*"))(allow network-outbound (remote ip "localhost:*"))'

/** Port 9 is discard; nothing listens on it, so a proxied request fails at once. */
const DEAD_PROXY = 'http://127.0.0.1:9'

export const OFFLINE_ENV: Record<string, string> = {
  HTTP_PROXY: DEAD_PROXY,
  HTTPS_PROXY: DEAD_PROXY,
  ALL_PROXY: DEAD_PROXY,
  http_proxy: DEAD_PROXY,
  https_proxy: DEAD_PROXY,
  all_proxy: DEAD_PROXY,
  // Local servers the command starts for itself are not "the network".
  NO_PROXY: 'localhost,127.0.0.1,::1',
  no_proxy: 'localhost,127.0.0.1,::1',
  npm_config_offline: 'true',
  YARN_ENABLE_OFFLINE_MODE: '1',
  PIP_NO_INDEX: '1',
  UV_OFFLINE: '1',
  CARGO_NET_OFFLINE: 'true',
  GOPROXY: 'off'
}

export interface Launch {
  file: string
  args: string[]
  /** Windows goes through Node's own cmd.exe quoting rather than ours. */
  shell: boolean
  env: NodeJS.ProcessEnv
  /** What actually stands between the command and the network. */
  network: 'open' | 'sandboxed' | 'environment-only'
}

export function launchFor(
  command: string,
  opts: { networkAccess: boolean; platform: NodeJS.Platform; sandboxExec: string | null; env: NodeJS.ProcessEnv }
): Launch {
  // A credential prompt from git has no terminal to appear in, so it would wait
  // until the timeout; failing straight away is the better answer.
  const env: NodeJS.ProcessEnv = { ...opts.env, GIT_TERMINAL_PROMPT: '0', ...QUIET_GIT_ENV }
  if (!opts.networkAccess) Object.assign(env, OFFLINE_ENV)

  if (opts.platform === 'win32') {
    return { file: command, args: [], shell: true, env, network: opts.networkAccess ? 'open' : 'environment-only' }
  }
  if (!opts.networkAccess && opts.sandboxExec) {
    return {
      file: opts.sandboxExec,
      args: ['-p', NO_NETWORK_PROFILE, '/bin/sh', '-c', command],
      shell: false,
      env,
      network: 'sandboxed'
    }
  }
  return {
    file: '/bin/sh',
    args: ['-c', command],
    shell: false,
    env,
    network: opts.networkAccess ? 'open' : 'environment-only'
  }
}

/**
 * What the run log says when network access is off and nothing enforces it.
 *
 * On macOS the only real block is `sandbox-exec`, which Apple has deprecated.
 * Where it is gone or refuses to start, commands ran with the network open
 * while the setting still read "off" — nothing in the run said so, because
 * the notice was written for systems that never had a sandbox (checkup A19).
 */
export function networkNotice(os: NodeJS.Platform): { text: string; detail: string } {
  const detail =
    'Proxies point nowhere and package managers are told to stay offline; a tool that ignores both can still connect.'
  if (os === 'darwin') {
    return {
      text: 'Network access is off, but it is not enforced: sandbox-exec is missing or does not work on this Mac',
      detail
    }
  }
  return { text: 'Network access is off, but this system has no sandbox to enforce it', detail }
}

/** True when a sandboxed command failed because the sandbox itself would not start. */
export function sandboxFailed(output: string): boolean {
  return /sandbox-exec:|sandbox_apply|sandbox_init/i.test(output)
}

/** After `sandboxFailed`: later commands go without it, and say so. */
export function forgetSandboxExec(): void {
  probed = null
}

let probed: string | null | undefined

/**
 * The `sandbox-exec` binary when it works on this machine, else null.
 *
 * It is deprecated and still present; a Mac where it has gone, or where Rorbu
 * itself already runs sandboxed, gets the environment-only fallback rather than
 * every command failing.
 */
export function workingSandboxExec(platform: NodeJS.Platform = process.platform): string | null {
  if (probed !== undefined) return probed
  probed = null
  const binary = '/usr/bin/sandbox-exec'
  if (platform === 'darwin' && existsSync(binary)) {
    const result = spawnSync(binary, ['-p', NO_NETWORK_PROFILE, '/usr/bin/true'], { timeout: 5000 })
    if (result.status === 0) probed = binary
  }
  return probed
}

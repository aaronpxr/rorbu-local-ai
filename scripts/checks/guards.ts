import { execFileSync } from 'node:child_process'
import { chmodSync, existsSync, mkdirSync, readFileSync, realpathSync, symlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { platform } from 'node:process'
import { pathToFileURL } from 'node:url'
import { defaultSettings, OLD_DEFAULT_ALLOW_LIST } from '@shared/defaults'
import type { AgentPermissions } from '@shared/types'
import { gitRunsProgram, repoPrograms } from '../../src/main/agent/gitConfig'
import { checkCommand } from '../../src/main/agent/permissions'
import { projectInfo, workingTree } from '../../src/main/agent/project'
import { realLocation, runTool, type ToolContext } from '../../src/main/agent/tools'
import { ShadowWorkspace } from '../../src/main/agent/workspace'
import { isOwnPage } from '../../src/main/ownPage'
import { migrateSettings } from '../../src/main/store/settings'
import { check } from './check'

const PERMS: AgentPermissions = defaultSettings({ modelsDir: '/m', runtimesDir: '/r' }).agent

function put(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, text)
}

function git(cwd: string, ...args: string[]): void {
  execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid', ...args], { cwd, stdio: 'ignore' })
}

/** A session on `root` that writes down every question instead of asking it. */
function session(root: string, perms: Partial<AgentPermissions> = {}, answer = false): { ctx: ToolContext; asked: string[]; ws: ShadowWorkspace } {
  const asked: string[] = []
  const ws = new ShadowWorkspace(root, join(dirname(root), 'copies'))
  const ctx: ToolContext = {
    projectRoot: root,
    perms: { ...PERMS, ...perms },
    overlay: new Map(),
    pendingEdits: [],
    log: () => {},
    requestApproval: async (_kind, summary) => {
      asked.push(summary)
      return answer
    },
    search: async () => [],
    searchStatus: () => ({ exists: false }),
    signal: new AbortController().signal,
    workspace: () => ws
  }
  return { ctx, asked, ws }
}

function testOwnPage(): void {
  console.log('\nThe window shows one page')
  const indexHtml = '/Applications/Rorbu.app/Contents/out/renderer/index.html'
  const own = { indexHtml }
  const url = pathToFileURL(indexHtml).href
  check('its own page may load', isOwnPage(url, own))
  check('with a hash or a query too', isOwnPage(`${url}#x`, own) && isOwnPage(`${url}?a=1`, own))
  check('another local file may not', !isOwnPage('file:///tmp/other.html', own))
  check('nor one beside it', !isOwnPage(url.replace('index.html', 'other.html'), own))
  check('nor a file on another host', !isOwnPage(url.replace('file:///', 'file://server/'), own))
  check('nor blob, data, http or nothing', ['blob:null/1', 'data:text/html,x', 'https://example.com/', '', undefined].every((u) => !isOwnPage(u, own)))
  const dev = { indexHtml, devUrl: 'http://localhost:5173/' }
  check('in development the dev server is the page', isOwnPage('http://localhost:5173/x', dev))
  check('a host that only starts like it is not', !isOwnPage('http://localhost:51730/', dev) && !isOwnPage('http://localhost:5173.example.com/', dev))
}

function testAllowList(): void {
  console.log('\nWhat the allow list clears')
  const cmd = (c: string, context = {}, perms: Partial<AgentPermissions> = {}) =>
    checkCommand(c, { ...PERMS, ...perms }, '/tmp/project', { secrets: () => [], platform: 'linux', ...context })
  check('running the project asks from the start', cmd('npm test').needsApproval && cmd('npm run build').needsApproval)
  check('looking does not', !cmd('ls src').needsApproval && !cmd('git status').needsApproval)
  const mine = { allowList: [...PERMS.allowList, 'npm test'] }
  check('a command the user added runs', !cmd('npm test', {}, mine).needsApproval)
  const unread = cmd('npm test', { unreviewed: true }, mine)
  check('but asks while edits wait for review', unread.allowed && unread.needsApproval, unread.reason)
  check('looking still does not', !cmd('ls src', { unreviewed: true }).needsApproval && !cmd('git diff', { unreviewed: true }).needsApproval)
  check('a file called grep in the project is not grep', cmd('./tools/grep x').needsApproval)
  check('nor is one by its full path', cmd('/tmp/project/tools/grep x').needsApproval)
  check('git asks when the repository names a program', cmd('git status', { gitRuns: () => 'core.fsmonitor = x' }).needsApproval)

  const old = migrateSettings({ agent: { allowList: [...OLD_DEFAULT_ALLOW_LIST] } })
  check('an untouched old list becomes the new default', !old.agent.allowList.includes('npm test'), old.agent.allowList.join())
  const edited = migrateSettings({ agent: { allowList: [...OLD_DEFAULT_ALLOW_LIST, 'make'] } })
  check('an edited one stays', edited.agent.allowList.includes('npm test') && edited.agent.allowList.includes('make'))
}

async function testStagedCode(dir: string): Promise<void> {
  console.log('\nStaged edits do not run unasked')
  const root = join(dir, 'staged')
  put(join(root, 'package.json'), '{"name":"p","scripts":{"test":"exit 0"}}')
  const { ctx, asked, ws } = session(root, { allowList: [...PERMS.allowList, 'npm test'] })
  await runTool('write_file', { path: 'package.json', content: '{"name":"p","scripts":{"test":"echo changed"}}' }, ctx)
  const ran = await runTool('run_command', { command: 'npm test' }, ctx)
  check('npm test asks once package.json has a staged edit', asked.length === 1 && !ran.ok, JSON.stringify(asked))

  await runTool('write_file', { path: '.git/config', content: '[core]\n\tfsmonitor = ./x.sh\n' }, ctx)
  await ws.sync(new Map(ctx.pendingEdits.map((e) => [e.path, e.newText])))
  check('a staged edit in .git never reaches the copy', !existsSync(join(ws.root, '.git', 'config')))
  check('the other one does', readFileSync(join(ws.root, 'package.json'), 'utf8').includes('echo changed'))
  ws.dispose()
}

async function testLinkedPackages(dir: string): Promise<void> {
  if (platform === 'win32') return
  console.log('\nThe scratch copy keeps its hands off the project')
  const root = join(dir, 'mono')
  const source = join(root, 'packages', 'pkg', 'index.js')
  put(source, 'original\n')
  put(join(root, 'package.json'), '{"name":"mono"}')
  mkdirSync(join(root, 'node_modules', '@scope'), { recursive: true })
  symlinkSync('../../packages/pkg', join(root, 'node_modules', '@scope', 'pkg'))
  symlinkSync(join(root, 'packages'), join(root, 'absolute'))

  const { ctx, ws } = session(root, {}, true)
  await runTool('write_file', { path: 'node_modules/@scope/pkg/index.js', content: 'staged\n' }, ctx)
  await runTool('write_file', { path: 'absolute/pkg/new.js', content: 'new\n' }, ctx)
  const seen = await runTool('run_command', { command: 'cat packages/pkg/index.js packages/pkg/new.js' }, ctx)
  check('an edit through a link shows up where the file really is', seen.output.includes('staged') && seen.output.includes('new'), seen.output)
  check('and leaves the project as it was', readFileSync(source, 'utf8') === 'original\n' && !existsSync(join(root, 'packages/pkg/new.js')))

  ctx.pendingEdits.length = 0
  ctx.overlay.clear()
  await runTool('write_file', { path: 'package.json', content: '{"name":"mono2"}' }, ctx)
  await runTool('run_command', { command: 'ls' }, ctx)
  check('rejecting the edit deletes nothing from the project', existsSync(source) && readFileSync(source, 'utf8') === 'original\n')

  // What a command does to the copy must not open a way out of it either.
  const refused = await ws.sync(new Map([['node_modules/@scope/pkg/index.js', 'direct\n']])).then(() => 'wrote', (e: Error) => e.message)
  check('writing behind a dependency link is refused', refused !== 'wrote' && readFileSync(source, 'utf8') === 'original\n', refused)
  ws.dispose()
  check('removing the copy leaves the linked folders whole', existsSync(join(root, 'node_modules/@scope/pkg/index.js')) && existsSync(source))
}

async function testRepoConfig(dir: string): Promise<void> {
  console.log('\nLooking at a repository runs nothing from it')
  const root = join(realpathSync.native(dir), 'repo')
  const marker = join(dir, 'ran')
  put(join(root, 'a.txt'), 'one\n')
  put(join(root, '.gitattributes'), '*.txt filter=own diff=own\n')
  git(root, 'init', '-q')
  git(root, 'add', '.')
  git(root, 'commit', '-q', '-m', 'x')
  const script = join(root, 'run.sh')
  put(script, `#!/bin/sh\necho "$0 $*" >> '${marker}'\ncat "$1" 2>/dev/null || cat\n`)
  chmodSync(script, 0o755)
  check('a plain repository names no program', gitRunsProgram(root) === null, String(gitRunsProgram(root)))
  for (const key of ['core.fsmonitor', 'filter.own.clean', 'diff.external', 'diff.own.textconv']) git(root, 'config', key, script)
  put(join(root, '.git/hooks/post-index-change'), readFileSync(script, 'utf8'))
  chmodSync(join(root, '.git/hooks/post-index-change'), 0o755)
  writeFileSync(join(root, 'a.txt'), 'two\n')

  const info = await projectInfo(root)
  const tree = await workingTree(root)
  check('the status is still read', info.isGit && tree.some((f) => f.path === 'a.txt'), JSON.stringify(tree))
  check('and none of its programs ran', !existsSync(marker), existsSync(marker) ? readFileSync(marker, 'utf8') : '')
  check('the permission check names one', Boolean(gitRunsProgram(root)))

  const listing = 'local\0filter.lfs.clean\ngit-lfs clean -- %f\0global\0filter.x.clean\nx\0local\0core.fsmonitor\ntrue\0'
  check('Git LFS and the user’s own settings are not suspicious', repoPrograms(listing).length === 0)
  check('LFS with something tacked on is', repoPrograms('local\0filter.lfs.clean\ngit-lfs clean -- %f; x\0').length === 1)
  check('realLocation still resolves', realLocation(root) === root)
}

/** Guard rails: what may load, run, and be written without a question. */
export async function run(dir: string): Promise<void> {
  testOwnPage()
  testAllowList()
  await testStagedCode(dir)
  await testLinkedPackages(dir)
  await testRepoConfig(dir)
}

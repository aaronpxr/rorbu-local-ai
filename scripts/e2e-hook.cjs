/* Drives the real Rorbu main process against a fake OpenAI-compatible server. */
const { app, dialog } = require('electron')
const { createServer } = require('node:http')
const { createServer: createNetServer } = require('node:net')
const { mkdtempSync, rmSync, writeFileSync } = require('node:fs')
const { tmpdir } = require('node:os')
const { dirname, join } = require('node:path')
const { pathToFileURL } = require('node:url')

let served = 0
/** Requests that arrived carrying a schema, and how many were turned down. */
const formats = { seen: 0, refused: 0, refuseUntil: 0 }

const fake = createServer(async (req, res) => {
  const chunks = []
  for await (const c of req) chunks.push(c)
  const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : {}
  served++

  if (body.response_format) {
    formats.seen++
    // Stand in for an older llama.cpp build for the first few calls, so the
    // fallback is exercised rather than assumed.
    if (formats.refused < formats.refuseUntil) {
      formats.refused++
      res.writeHead(400, { 'Content-Type': 'application/json' })
      return res.end(JSON.stringify({ error: { message: 'Unknown parameter: response_format' } }))
    }
  }

  if (req.url === '/v1/models') {
    res.writeHead(200, { 'Content-Type': 'application/json' })
    return res.end(JSON.stringify({ data: [{ id: 'fake-model' }] }))
  }
  if (req.url === '/v1/chat/completions') {
    const last = [...(body.messages ?? [])].reverse().find((m) => m.role === 'user')
    const text = `You said: ${typeof last?.content === 'string' ? last.content : '(structured)'}`
    if (body.stream) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      // A reply that takes long enough to interrupt on purpose. Without one,
      // every stream finishes before a Stop could ever land, and the stop path
      // is untestable.
      const slow = text.includes('slowly')
      for (const word of text.split(' ')) {
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: word + ' ' } }] })}\n\n`)
        if (slow) await new Promise((r) => setTimeout(r, 120))
      }
      res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 5, completion_tokens: 6 } })}\n\n`)
      res.write('data: [DONE]\n\n')
      return res.end()
    }
    res.writeHead(200, { 'Content-Type': 'application/json' })
    return res.end(JSON.stringify({ choices: [{ message: { content: text }, finish_reason: 'stop' }], usage: { prompt_tokens: 5, completion_tokens: 6 } }))
  }
  res.writeHead(404).end()
})

let failures = 0
const check = (name, ok, detail) => {
  console.log(`${ok ? '  ok  ' : '  FAIL'} ${name}${ok || !detail ? '' : ` — ${detail}`}`)
  if (!ok) failures++
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

/**
 * Polls `probe` until it returns something truthy, and returns that — or the
 * last value once `timeout` runs out, so the check after it fails with detail.
 *
 * Fixed sleeps sized for a fast Linux box were what this replaced: too short on
 * a loaded Windows or macOS runner, and dead time everywhere else.
 */
async function waitFor(probe, timeout = 20_000) {
  const until = Date.now() + timeout
  let last
  while (Date.now() < until) {
    last = await probe()
    if (last) return last
    await sleep(100)
  }
  return last
}

/** A port nothing is listening on right now. */
function freePort() {
  return new Promise((resolve, reject) => {
    const probe = createNetServer()
    probe.once('error', reject)
    probe.listen(0, '127.0.0.1', () => {
      const { port } = probe.address()
      probe.close(() => resolve(port))
    })
  })
}

/**
 * Anything the renderer logged as an error while booting.
 *
 * The IPC checks below drive the main process and would pass with a renderer
 * that never rendered — a React error boundary or a bad import shows up only
 * here.
 */
const consoleErrors = []

async function drive(wc) {
  const run = (expr) => wc.executeJavaScript(`(async () => { try { return { ok: true, value: await (${expr}) } } catch (e) { return { ok: false, error: String(e && e.message || e) } } })()`)

  console.log('\nThe window actually rendered')

  const mounted = await run("document.querySelector('#root')?.childElementCount ?? 0")
  check('React mounted something', (mounted.value ?? 0) > 0, JSON.stringify(mounted))
  const shell = await run("Boolean(document.querySelector('.app') && document.querySelector('.rail'))")
  check('the app shell is on screen', shell.value === true, JSON.stringify(shell))
  const workspace = await run(
    "['.thread', '.empty', '.onboard', '.sidebar'].some((s) => document.querySelector(s) !== null)"
  )
  check('a workspace is showing', workspace.value === true, JSON.stringify(workspace))
  check('nothing errored while booting', consoleErrors.length === 0, consoleErrors.slice(0, 3).join(' | '))

  console.log('\nThe window stays on its own page')

  const stray = join(mkdtempSync(join(tmpdir(), 'rorbu-e2e-page-')), 'other.html')
  writeFileSync(stray, '<!doctype html><title>other</title>')
  const home = wc.getURL()
  await run(`(() => { const a = document.createElement('a'); a.href = ${JSON.stringify(pathToFileURL(stray).href)}; document.body.append(a); a.click(); a.remove() })()`)
  await sleep(600)
  check('a link to another local file goes nowhere', wc.getURL() === home, wc.getURL())
  const answers = await run('window.rorbu.app.info().then((i) => Boolean(i.version))')
  check('and the page still gets answers', answers.value === true, JSON.stringify(answers))
  rmSync(dirname(stray), { recursive: true, force: true })

  console.log('\nEnd-to-end through the real IPC surface')

  const probe = await run('window.rorbu.engine.probe()')
  const provider = (probe.value ?? []).find((p) => p.endpoint.includes('11434'))
  check('discovers the local OpenAI endpoint', Boolean(provider), JSON.stringify(probe))
  if (!provider) return

  const modelId = `external:${provider.id}:fake-model`
  const loaded = await run(`window.rorbu.engine.load(${JSON.stringify(modelId)})`)
  check('loads it as a model', loaded.ok && loaded.value.status === 'ready', JSON.stringify(loaded))

  const created = await run('window.rorbu.chat.create()')
  check('creates a conversation', created.ok && Boolean(created.value.id), JSON.stringify(created))
  const chatId = created.value.id

  const sent = await run(`window.rorbu.chat.send({ conversationId: ${JSON.stringify(chatId)}, text: 'ping from the test' })`)
  check('sends a message without throwing', sent.ok, JSON.stringify(sent))

  const fetched = await waitFor(async () => {
    const got = await run(`window.rorbu.chat.get(${JSON.stringify(chatId)})`)
    return (got.value?.messages ?? []).some((m) => m.role === 'assistant' && m.stats) && got
  })
  const messages = fetched.value?.messages ?? []
  check('stores both turns', messages.length >= 2, `got ${messages.length}`)

  // The fake echoes the message, so this is an answer with HTML of its own.
  const html = 'one<br>two <a href="/tmp/other.html" class="btn" data-external>open</a> [ok](https://example.com)'
  await run(`window.rorbu.chat.send({ conversationId: ${JSON.stringify(chatId)}, text: ${JSON.stringify(html)} })`)
  await waitFor(() => run("Boolean(document.querySelector('.conv-row button'))").then((r) => r.value))
  await run("document.querySelector('.conv-row button').click()")
  const shown = await waitFor(async () => {
    const links = await run("[...document.querySelectorAll('.md a')].map((a) => a.getAttribute('href')).join()")
    return links.value
  })
  check('an answer’s own HTML is text, its Markdown link is a link', shown === 'https://example.com', String(shown))
  const breaks = await run("[...document.querySelectorAll('.md')].some((m) => m.querySelector('br') && m.textContent.includes('<a href='))")
  check('and a line break still breaks the line', breaks.value === true, JSON.stringify(breaks))
  const reply = messages.find((m) => m.role === 'assistant')
  check('the model reply came back', Boolean(reply?.content?.includes('ping from the test')), JSON.stringify(reply?.content))
  check('records generation stats', Boolean(reply?.stats && reply.stats.tokens > 0), JSON.stringify(reply?.stats))

  const listed = await run('window.rorbu.chat.list()')
  check('the conversation is listed', (listed.value ?? []).some((c) => c.id === chatId))

  /**
   * Stopping is not failing.
   *
   * Both used to end on the same `error` event, so the Stop button raised a red
   * "Generation failed" toast every time it was pressed — and the streamed text
   * was thrown away and re-fetched, which blinked on every completed reply too.
   */
  await run("(() => { window.__streamEvents = []; window.rorbu.chat.onStream((_id, e) => { window.__streamEvents.push(e.type) }); return 'listening' })()")
  const slowChat = await run('window.rorbu.chat.create()')
  const slowId = slowChat.value.id
  await run(`(window.rorbu.chat.send({ conversationId: ${JSON.stringify(slowId)}, text: 'answer this slowly please' }).catch(() => {}), 'sent')`)
  // Stop once the reply is under way, not after a guessed delay: on a slow
  // runner a fixed wait could land before the first word or after the last.
  await waitFor(async () => ((await run('window.__streamEvents')).value ?? []).includes('delta'))
  await run(`window.rorbu.chat.stop(${JSON.stringify(slowId)})`)
  await waitFor(async () => {
    const seen = (await run('window.__streamEvents')).value ?? []
    return seen.includes('done') || seen.includes('error')
  })

  const events = await run('window.__streamEvents')
  check('stopping does not raise an error', !(events.value ?? []).includes('error'), JSON.stringify(events.value))
  check('and closes the stream cleanly', (events.value ?? []).includes('done'), JSON.stringify(events.value))

  const stopped = await waitFor(async () => {
    const got = await run(`window.rorbu.chat.get(${JSON.stringify(slowId)})`)
    return (got.value?.messages ?? []).some((m) => m.role === 'assistant' && m.content?.trim()) && got
  }, 5_000)
  const partial = (stopped.value?.messages ?? []).find((m) => m.role === 'assistant')
  check('a stopped reply keeps what had arrived', Boolean(partial?.content?.trim()), JSON.stringify(partial?.content))
  check('and is not stored as an error', !partial?.error, JSON.stringify(partial?.error))

  // On screen, once. A streamed bubble that is never retired is a ghost; one
  // retired too early is the flicker this replaced.
  await run("document.querySelector('.rail__btn[title=\"chat\"]')?.click()")
  await waitFor(async () => (await run("document.querySelector('.conv-row') !== null")).value)
  // The row is a div; the handler is on the button inside it.
  await run(`document.querySelector('.conv-row')?.querySelector('button')?.click()`)
  // rows and mode only say why, when the counts are wrong.
  const countTurns = `({
    user: document.querySelectorAll('.msg-user').length,
    ai: document.querySelectorAll('.msg-ai').length,
    rows: document.querySelectorAll('.conv-row').length,
    mode: document.querySelector('.rail__btn.is-active')?.title
  })`
  // Wait for the thread to show up, then a little longer: the failure this
  // guards against is a bubble that appears twice, and that would come late.
  await waitFor(async () => (await run(countTurns)).value?.ai > 0, 5_000)
  await sleep(300)
  const thread = await run(countTurns)
  check('every turn is on screen exactly once', thread.value?.user === 1 && thread.value?.ai === 1, JSON.stringify(thread.value))

  await run(`window.rorbu.chat.remove(${JSON.stringify(slowId)})`)

  // The app's own OpenAI-compatible server, proxying to the same fake backend.
  // Whatever port is free: a fixed one collides with anything else the
  // machine happens to run there.
  const serverPort = await freePort()
  const serverBase = `http://127.0.0.1:${serverPort}`
  await run(`window.rorbu.settings.patch({ server: { port: ${serverPort} } })`)
  const started = await run('window.rorbu.server.start()')
  check('local server starts', started.ok && started.value.running, JSON.stringify(started))

  if (started.ok && started.value.running) {
    const models = await fetch(`${serverBase}/v1/models`).then((r) => r.json())
    check('server lists models', Array.isArray(models.data), JSON.stringify(models).slice(0, 120))

    const completion = await fetch(`${serverBase}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: 'local', messages: [{ role: 'user', content: 'via the server' }] })
    }).then((r) => r.json())
    check('server answers a completion', completion.choices?.[0]?.message?.content?.includes('via the server'), JSON.stringify(completion).slice(0, 200))
    await run('window.rorbu.server.stop()')
  }

  // The Code view has to be able to get back to an empty task prompt.
  const fs = require('node:fs')
  const os = require('node:os')
  const path = require('node:path')
  const { execFileSync } = require('node:child_process')
  const proj = fs.mkdtempSync(path.join(os.tmpdir(), 'rorbu-agent-'))
  fs.writeFileSync(path.join(proj, 'README.md'), '# fixture\n')
  fs.writeFileSync(path.join(proj, 'main.py'), 'print("hi")\n')

  // A real repository, so the commit path is exercised rather than mocked.
  let isRepo = false
  try {
    const git = (...args) => execFileSync('git', args, { cwd: proj, stdio: 'pipe' })
    git('init', '-q')
    git('config', 'user.email', 'e2e@example.invalid')
    git('config', 'user.name', 'Rorbu E2E')
    // Commit the fixture itself, or its own files show up as untracked later
    // and the working-tree assertions below would be testing the fixture.
    git('add', '-A')
    git('commit', '-q', '-m', 'root')
    isRepo = true
  } catch {
    console.log('  ...  git is unavailable; skipping the commit checks')
  }

  // The agent only works inside a directory the user actually opened, so drive
  // the real open flow rather than handing it a path from nowhere — that is
  // also the only way this covers the guard on the agent channel.
  const realOpenDialog = dialog.showOpenDialog
  dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [proj] })
  const opened = await run('window.rorbu.project.open()')
  dialog.showOpenDialog = realOpenDialog
  check('opens a project', opened.ok && opened.value?.path === proj, JSON.stringify(opened).slice(0, 200))

  const treed = await run(`window.rorbu.project.tree(${JSON.stringify(proj)})`)
  check('reads the project tree', treed.ok && (treed.value ?? []).length >= 2, JSON.stringify(treed).slice(0, 160))

  const outside = await run(`window.rorbu.project.tree(${JSON.stringify(os.tmpdir())})`)
  check('refuses a path outside any open project', !outside.ok, JSON.stringify(outside).slice(0, 160))

  // One agent, one conversation. What the message turns out to be — an answer or
  // a job — is the agent's decision, so both shapes go through the same call.
  const send = (text) =>
    run(`window.rorbu.agent.send({ text: ${JSON.stringify(text)}, projectPath: ${JSON.stringify(proj)} })`)

  const asked = await send('What does this project do?')
  check('takes a question', asked.ok && Boolean(asked.value?.id), JSON.stringify(asked).slice(0, 200))
  const sessionId = asked.value?.id
  const terminal = (st) => ['done', 'error', 'cancelled'].includes(st?.status)
  const settled = (ready) =>
    waitFor(async () => {
      const st = await run('window.rorbu.agent.state()')
      return terminal(st.value) && ready(st.value) && st
    }).then(async (st) => st || run('window.rorbu.agent.state()'))

  let state = await settled((st) => (st.messages ?? []).some((m) => m.role === 'assistant' && !m.pending && m.content))
  check('the turn reaches a terminal state', ['done', 'error', 'cancelled'].includes(state.value?.status), state.value?.status)
  // The whole point of triage: a question is not a work order.
  check('a question does not become a plan', (state.value?.steps ?? []).length === 0, JSON.stringify((state.value?.steps ?? []).map((s) => s.title)))
  const answered = (state.value?.messages ?? []).filter((m) => m.role === 'assistant' && !m.pending && m.content)
  check('and it answers', answered.length > 0, `${answered.length} replies`)

  const tasked = await send('add a licence header to index.js')
  check('takes a job in the same field', tasked.ok, JSON.stringify(tasked).slice(0, 160))
  // The first turn's "done" is still on the record until the second one
  // starts, so wait for the second question and its steps, not just a status.
  state = await settled(
    (st) => (st.messages ?? []).filter((m) => m.role === 'user').length === 2 && (st.steps ?? []).length > 0
  )
  check('a job becomes steps', (state.value?.steps ?? []).length > 0, JSON.stringify((state.value?.steps ?? []).map((s) => s.title)))
  check('no step is left spinning', !(state.value?.steps ?? []).some((s) => s.status === 'running'), JSON.stringify((state.value?.steps ?? []).map((s) => s.status)))
  check('every step knows its turn', (state.value?.steps ?? []).every((s) => typeof s.turn === 'number'), JSON.stringify((state.value?.steps ?? []).map((s) => s.turn)))

  // Both messages belong to one session — that is what makes it a conversation
  // rather than two runs that happen to share a project.
  check('both turns are one session', state.value?.id === sessionId, `${state.value?.id} vs ${sessionId}`)
  const spoken = state.value?.messages ?? []
  check('both questions are on the record', spoken.filter((m) => m.role === 'user').length === 2, `${spoken.filter((m) => m.role === 'user').length} user turns`)
  check('the agent speaks as it works', spoken.some((m) => m.role === 'assistant' && /done/i.test(m.content)), JSON.stringify(spoken.slice(-1)[0]?.content ?? '').slice(0, 140))

  // The layout the conversation lives in. Two columns, one composer: a DOM check
  // rather than a claim, because "the two fields became one" is exactly the kind
  // of change that typechecks perfectly and renders as neither.
  await run("document.querySelector('.rail__btn[title=\"code\"]')?.click()")
  await waitFor(async () => (await run("document.querySelector('.convo') !== null && document.querySelector('.activity') !== null")).value, 5_000)
  const layout = await run(`(() => {
    const convo = document.querySelector('.convo')
    if (!convo) return 'no conversation column'
    if (!document.querySelector('.activity')) return 'no activity panel'
    const composers = document.querySelectorAll('.convo textarea').length
    if (composers !== 1) return \`\${composers} composers\`
    return document.querySelectorAll('.activity__tab').length
  })()`)
  check('the Code view is one conversation and one activity panel', layout.value === 3, JSON.stringify(layout))

  const geometry = await run(`(() => {
    const box = (sel) => Math.round(document.querySelector(sel)?.getBoundingClientRect().width ?? 0)
    return { tree: box('.sidebar'), convo: box('.convo'), activity: box('.activity'), overflow: document.body.scrollWidth - document.body.clientWidth }
  })()`)
  const g = geometry.value ?? {}
  check('all three columns have width', g.tree > 0 && g.convo > 200 && g.activity > 200, JSON.stringify(g))
  check('and nothing spills sideways', g.overflow <= 0, JSON.stringify(g))

  const cleared = await run('window.rorbu.agent.clear()')
  check('a finished session can be cleared', cleared.ok && cleared.value?.cleared, JSON.stringify(cleared))
  state = await run('window.rorbu.agent.state()')
  check('the Code view returns to an empty composer', state.value === null, JSON.stringify(state.value)?.slice(0, 80))

  const designed = await run("window.rorbu.design.create('E2E design')")
  check('creates a design project', designed.ok && Boolean(designed.value.id), JSON.stringify(designed).slice(0, 140))

  const hw = await run('window.rorbu.hardware.snapshot()')
  check('reads real hardware', hw.ok && hw.value.cpu.brand.length > 0, JSON.stringify(hw.value?.cpu))
  check('detects at least one backend', (hw.value?.availableBackends ?? []).length > 0, JSON.stringify(hw.value?.availableBackends))

  const runtimes = await run('window.rorbu.runtimes.list()')
  check('lists inference runtimes', runtimes.ok && Array.isArray(runtimes.value), JSON.stringify(runtimes).slice(0, 120))

  // Opt-in: downloads a real llama.cpp build (10-40 MB) and checks it runs.
  if (process.env.RORBU_E2E_RUNTIME) {
    const backend = hw.value?.recommendedBackend ?? 'cpu'
    console.log(`  ...  installing the ${backend} runtime for real`)
    const installed = await run(`window.rorbu.runtimes.install(${JSON.stringify(backend)})`)
    check('installs a llama.cpp runtime', installed.ok && installed.value?.installed, JSON.stringify(installed).slice(0, 300))
    if (installed.ok) {
      check('the binary landed on disk', Boolean(installed.value.path), installed.value.path)
      // Not just any number: llama.cpp 1.1.1 was once read as "b1", and a runtime
      // taken for that old got arguments it refuses. b6325 is FLASH_ATTN_VALUE_BUILD.
      const build = Number(/^b(\d+)$/.exec(String(installed.value.version))?.[1] ?? 0)
      check('it reports a believable build number', build >= 6325, String(installed.value.version))
      // The switches serverArgs() passes a current build. `--version` comes last, so
      // llama-server reads all of them, then exits without needing a model.
      const flags = ['-c', '4096', '-t', '2', '-b', '512', '-ub', '512', '-a', 'x', '--jinja', '--flash-attn', 'on', '--load-mode', 'mmap+mlock']
      const accepted = require('child_process').spawnSync(installed.value.path, [...flags, '--version'], {
        encoding: 'utf8',
        timeout: 60_000,
        cwd: path.dirname(installed.value.path),
        env: { ...process.env, LD_LIBRARY_PATH: path.dirname(installed.value.path) }
      })
      const said = `${accepted.stdout ?? ''}${accepted.stderr ?? ''}`
      check('it accepts the arguments Rorbu starts it with', /version/i.test(said) && !/error while handling|invalid argument/i.test(said), said.slice(0, 300))
      const relisted = await run('window.rorbu.runtimes.list()')
      const active = (relisted.value ?? []).find((r) => r.installed && r.source === 'managed')
      check('it shows up as installed', Boolean(active), JSON.stringify((relisted.value ?? []).map((r) => [r.backend, r.installed, r.version])))
    }
  }

  // The chat list is rendered from the same store the IPC calls above filled,
  // so by now it has a row to look at.
  console.log('\nThe chat list is operable')
  await run("window.rorbu && document.querySelector('.rail__btn')?.click()")
  await waitFor(async () => (await run("document.querySelector('.conv-row .conv__actions') !== null")).value, 5_000)

  const rowShape = await run(`(() => {
    const row = document.querySelector('.conv-row')
    if (!row) return 'no row'
    const actions = row.querySelector('.conv__actions')
    if (!actions) return 'actions not inside the row'
    return actions.querySelectorAll('button').length
  })()`)
  // The actions used to be a sibling of .conv while the CSS revealed them with
  // `.conv:hover .conv__actions` — a selector that could never match, so pin
  // the containment rather than trusting the stylesheet.
  check('row actions live inside the hover target', rowShape.value === 4, JSON.stringify(rowShape))

  const composer = await run(
    "Boolean(document.querySelector('.composer__input') && document.querySelector('.composer__send'))"
  )
  check('the composer is there', composer.value === true, JSON.stringify(composer))

  if (isRepo) {
    console.log('\nCommitting without leaving the app')
    fs.writeFileSync(path.join(proj, 'main.py'), 'print("hello")\n')
    fs.writeFileSync(path.join(proj, 'new.txt'), 'added\n')

    const tree = await run(`window.rorbu.project.workingTree(${JSON.stringify(proj)})`)
    const paths = (tree.value ?? []).map((f) => f.path).sort()
    check('the working tree lists both changes', paths.join(',') === 'main.py,new.txt', JSON.stringify(paths))
    check('and marks the new file untracked', (tree.value ?? []).find((f) => f.path === 'new.txt')?.untracked === true)

    const diff = await run(`window.rorbu.project.fileDiff(${JSON.stringify(proj)}, 'main.py', false)`)
    check('a diff comes back for a tracked file', String(diff.value ?? '').includes('hello'), String(diff.value ?? '').slice(0, 80))
    const newDiff = await run(`window.rorbu.project.fileDiff(${JSON.stringify(proj)}, 'new.txt', false)`)
    check('an untracked file shows as an addition', String(newDiff.value ?? '').startsWith('+added'), String(newDiff.value ?? '').slice(0, 40))

    const committed = await run(
      `window.rorbu.project.commit(${JSON.stringify(proj)}, 'e2e: only one of them', ['main.py'])`
    )
    check('the commit succeeds', committed.ok && Boolean(committed.value?.hash), JSON.stringify(committed).slice(0, 200))

    const after = await run(`window.rorbu.project.workingTree(${JSON.stringify(proj)})`)
    const left = (after.value ?? []).map((f) => f.path)
    check('only the picked file was committed', left.join(',') === 'new.txt', JSON.stringify(left))

    const empty = await run(`window.rorbu.project.commit(${JSON.stringify(proj)}, '', [])`)
    check('an empty message is refused', !empty.ok, JSON.stringify(empty).slice(0, 120))
    const escaping = await run(`window.rorbu.project.commit(${JSON.stringify(proj)}, 'x', ['../../etc/passwd'])`)
    check('a path outside the project is refused', !escaping.ok, JSON.stringify(escaping).slice(0, 120))
  }

  console.log('\nRuns are kept, the index reports honestly')
  const history = await run('window.rorbu.agent.history()')
  check('the finished run was recorded', (history.value ?? []).length >= 1, JSON.stringify((history.value ?? []).length))
  const firstRun = (history.value ?? [])[0]
  if (firstRun) {
    check('with its task', typeof firstRun.task === 'string' && firstRun.task.length > 0, firstRun.task)
    check('and a terminal status', ['done', 'error', 'cancelled'].includes(firstRun.status), firstRun.status)
    const full = await run(`window.rorbu.agent.historyGet(${JSON.stringify(firstRun.id)})`)
    check('the whole run reads back', full.ok && full.value?.id === firstRun.id, JSON.stringify(full).slice(0, 140))
    check('without staged edits', (full.value?.pendingEdits ?? []).length === 0)
  }

  // No embedding model is installed here, so the index must report that it does
  // not exist and fail with something a person can act on — not a stack trace.
  const indexStatus = await run(`window.rorbu.index.status(${JSON.stringify(proj)})`)
  check('the index reports as missing', indexStatus.ok && indexStatus.value?.exists === false, JSON.stringify(indexStatus).slice(0, 160))
  const built = await run(`window.rorbu.index.build(${JSON.stringify(proj)})`)
  check('building without an embedder fails cleanly', !built.ok, String(built.error).slice(0, 120))
  check('and says what is missing', /Embedding/i.test(String(built.error)), String(built.error).slice(0, 120))
  const searched = await run(`window.rorbu.index.search(${JSON.stringify(proj)}, 'anything')`)
  check('searching an absent index returns nothing', searched.ok && (searched.value ?? []).length === 0, JSON.stringify(searched).slice(0, 120))

  // The design agent is the headline case: it kept a second, looser output
  // contract because small models broke the JSON. Constraining the sampler is
  // what makes that contract unnecessary — so the schema has to actually arrive.
  console.log('\nThe reply shape is pinned, and gives way when it cannot be')
  const before = formats.seen
  const design = await run('window.rorbu.design.create("Format-Test")')
  check('creates a design project', design.ok && Boolean(design.value?.id), JSON.stringify(design).slice(0, 120))

  await run(`window.rorbu.design.prompt(${JSON.stringify(design.value.id)}, "a pricing page")`)
  check('the design agent sends a schema', formats.seen > before, `${formats.seen - before} of its requests carried one`)

  // Now refuse the next one and check the run still completes.
  formats.refuseUntil = formats.refused + 1
  const refusedAt = formats.refused
  const afterRefusal = await run(`window.rorbu.design.prompt(${JSON.stringify(design.value.id)}, "make it dark")`)
  check('a refusal is actually delivered', formats.refused > refusedAt, `${formats.refused} refused`)
  check('and the prompt still returns a project', afterRefusal.ok && Boolean(afterRefusal.value?.id), JSON.stringify(afterRefusal).slice(0, 200))

  const designTurns = afterRefusal.value?.messages ?? []
  const lastSaid = designTurns[designTurns.length - 1]?.content ?? ''
  check(
    'without surfacing the refusal to the user',
    !/response_format|Unknown parameter/i.test(lastSaid),
    lastSaid.slice(0, 120)
  )

  await run(`window.rorbu.design.remove(${JSON.stringify(design.value.id)})`)
  await run(`window.rorbu.chat.remove(${JSON.stringify(chatId)})`)
  check('the fake backend was actually used', served > 2, `${served} requests`)
  // The project is still open in the app, and on Windows a folder something
  // holds a handle in cannot be deleted (EPERM) — that ended the run as a
  // failure after every check had passed. The fixture is the test's own
  // litter, not a check: retry briefly, then leave it to the temp folder.
  try {
    fs.rmSync(proj, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
  } catch (err) {
    console.log(`  ...  left the fixture project behind (${err.code ?? err.message})`)
  }
}

app.on('web-contents-created', (_e, wc) => {
  // console.error only. A stack from the renderer is the one failure the IPC
  // checks below cannot see. (Read from the details object; the positional
  // level and message arguments are deprecated.)
  wc.on('console-message', (details) => {
    if (details.level === 'error') consoleErrors.push(String(details.message).slice(0, 200))
  })

  wc.once('did-finish-load', async () => {
    // Until React has mounted and the external-server probe of the main
    // process has found the fake. Both used to be a guessed 2.6 s.
    // The shell waits for the hardware probe, which on a Windows runner (one
    // PowerShell query after another) took more than 20 seconds.
    await waitFor(async () => {
      const mounted = await wc.executeJavaScript("Boolean(document.querySelector('.app') && document.querySelector('.rail'))")
      return mounted && served > 0
    }, 90_000)
    try {
      await drive(wc)
    } catch (err) {
      console.log('  FAIL harness threw —', err.message)
      failures++
    }
    console.log(failures === 0 ? '\nAll end-to-end checks passed.' : `\n${failures} end-to-end check(s) failed.`)
    fake.close()
    process.exit(failures === 0 ? 0 : 1)
  })
})

/**
 * The fake answers on a port of its own, not on Ollama's 11434 where the app
 * looks: a real Ollama on the machine used to make the listen fail, or worse,
 * answer the test itself. The app's requests to Ollama's address are rerouted
 * here instead, so the probe still runs the path a user's Ollama would take.
 */
const PROBED = 'http://127.0.0.1:11434'
let fakeBase = ''
const fakeReady = new Promise((resolve) => {
  fake.listen(0, '127.0.0.1', () => {
    fakeBase = `http://127.0.0.1:${fake.address().port}`
    resolve()
  })
})
const urlOf = (input) => (typeof input === 'string' ? input : input instanceof URL ? input.href : input.url)

/**
 * The real runtime install (RORBU_E2E_RUNTIME) asks GitHub's API for the
 * release listing. CI runners share addresses and the anonymous limit is 60
 * an hour, so the nightly hands in its token — to the API host only.
 */
function withGithubToken(input, init) {
  if (!process.env.RORBU_E2E_RUNTIME || !process.env.GITHUB_TOKEN) return init
  if (!urlOf(input).startsWith('https://api.github.com/')) return init
  const headers = new Headers(init?.headers)
  headers.set('Authorization', `Bearer ${process.env.GITHUB_TOKEN}`)
  return { ...init, headers }
}

const realFetch = globalThis.fetch
globalThis.fetch = async (input, init) => {
  const url = urlOf(input)
  if (!url.startsWith(PROBED)) return realFetch(input, withGithubToken(input, init))
  await fakeReady
  return realFetch(fakeBase + url.slice(PROBED.length), init)
}

// Once the app is ready, externalFetch() (src/main/net.ts) goes through
// Electron's net.fetch rather than the global one, so the token has to ride
// there too. Without it the install asked anonymously and the nightly failed
// on GitHub's rate limit whenever the runner's address had used it up.
const { net } = require('electron')
const realNetFetch = net.fetch
net.fetch = (input, init) => realNetFetch.call(net, input, withGithubToken(input, init))

// If the run hangs, fail loudly instead of hanging with it. Linux finishes in
// seconds; a Windows runner has needed a few minutes, and a real runtime
// download (RORBU_E2E_RUNTIME) longer still.
setTimeout(() => {
  console.log(`\nTimed out before the run finished (${failures} check(s) had failed by then).`)
  process.exit(1)
}, process.env.RORBU_E2E_RUNTIME ? 900_000 : 300_000).unref?.()

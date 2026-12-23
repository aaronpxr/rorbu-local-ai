import { app, BrowserWindow, shell, crashReporter, dialog, powerMonitor, powerSaveBlocker, session } from 'electron'
import { join } from 'node:path'
import { platform } from 'node:process'
import { registerIpc } from './ipc'
import { isOwnPage } from './ownPage'
import { buildMenu } from './menu'
import { settings } from './store/settings'
import { applyShellPath } from './shellEnv'
import { models } from './models/registry'
import { engine } from './engine/manager'
import { chatService } from './chat/service'
import { chats } from './chat/store'
import { downloader } from './catalog/downloader'
import { localServer } from './server/openaiServer'
import { companion } from './companion/server'
import { agent } from './agent/loop'
import { checkForUpdates } from './updater'
import { watchAppearance, windowChrome } from './appearance'
import { attachContextMenu } from './contextMenu'
import { installConsoleLog, openLogsFolder } from './logger'
import { embedder } from './rag/embedder'
import { reapOrphanServers } from './engine/serverPids'
import { awakeReasons, setPowerBlocker } from './power'
import { invalidateHardwareCache, releaseHardwareProbes } from './hardware'
import { describeActiveWork } from './closeGuard'
import { runtimes } from './engine/runtimes'

// import.meta.dirname rather than a `const __dirname` of our own: under Vite 8
// electron-vite adds its CommonJS shim (`const __dirname = …`) after bundling,
// and a second top-level __dirname stopped the main process with a
// SyntaxError before it ran a line. updater.ts likewise.

// Crash dumps stay on this machine (in the crashDumps folder); nothing is ever
// uploaded. Started before anything else so a crash during startup is caught too.
crashReporter.start({ uploadToServer: false })
installConsoleLog()

let mainWindow: BrowserWindow | null = null
/** Set once the app is on its way out, so closing windows asks nothing more. */
let quitting = false

/**
 * On Windows and Linux Chromium fetches its Hunspell dictionaries from Google's
 * CDN the first time a text field is spell-checked — offline mode included,
 * which promises that nothing leaves the machine. With offline mode on, the
 * spell checker is simply off there. macOS uses the system's own checker and
 * downloads nothing.
 */
function applySpellcheck(): void {
  if (platform === 'darwin') return
  session.defaultSession.setSpellCheckerEnabled(!settings.get().privacy.offlineMode)
}

function activeWork(): string[] {
  const agentStatus = agent.state?.status
  return describeActiveWork({
    serverRunning: localServer.state.running,
    downloads: downloader
      .list()
      .filter((j) => j.status === 'downloading' || j.status === 'queued' || j.status === 'verifying').length,
    agentBusy: agentStatus === 'running' || agentStatus === 'planning' || agentStatus === 'waiting' || agentStatus === 'paused',
    generating: engine.state.status === 'generating',
    installingRuntime: runtimes.installingNow
  })
}

/**
 * A lid closed or a sleep chosen by hand still happens, blocker or not. The
 * downloads are paused cleanly on the way down — a transfer cut off by sleep
 * used to fail and wait for someone to notice — and picked up again after
 * waking, once the network has had a moment to come back.
 */
function watchSleep(): void {
  let pausedForSleep: string[] = []
  powerMonitor.on('suspend', () => {
    const reasons = awakeReasons()
    console.log('[power] going to sleep', reasons.length ? `while ${reasons.join(', ')}` : '')
    pausedForSleep = downloader
      .list()
      .filter((j) => j.status === 'downloading' || j.status === 'queued' || j.status === 'verifying')
      .map((j) => j.id)
    void downloader.suspendAll().catch((err: Error) => console.error('[power]', err.message))
  })
  powerMonitor.on('resume', () => {
    console.log('[power] awake again')
    // GPUs, free memory and the disk may all look different after a sleep.
    invalidateHardwareCache()
    const ids = pausedForSleep
    pausedForSleep = []
    if (!ids.length) return
    setTimeout(() => {
      for (const id of ids) {
        try {
          downloader.resume(id)
        } catch (err) {
          console.error('[power] could not resume download', id, (err as Error).message)
        }
      }
    }, 5000).unref()
  })
}

// The dev server's URL, honoured only in an unpackaged build. In a shipped app
// the variable would hand any page it names the whole preload API, agent
// commands included — the same reason the fuses close ELECTRON_RUN_AS_NODE.
const devRendererUrl = app.isPackaged ? undefined : process.env.ELECTRON_RENDERER_URL
const indexHtml = join(import.meta.dirname, '../renderer/index.html')

/** The one page the window may show, and the one that may call the main process. */
function ownPage(url: string | undefined): boolean {
  return isOwnPage(url, { indexHtml, devUrl: devRendererUrl })
}

// A remote debugger attached to the packaged app could drive that API too.
if (app.isPackaged && ['remote-debugging-port', 'remote-debugging-pipe'].some((s) => app.commandLine.hasSwitch(s))) {
  app.exit(1)
}

function createWindow(): BrowserWindow {
  const win = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1040,
    minHeight: 640,
    show: false,
    // Frame, title bar and first-paint colour follow the theme: macOS keeps its
    // traffic lights, Windows and Linux get the system's own buttons as an
    // overlay (Snap Layouts included) instead of ones drawn by the page.
    ...windowChrome(),
    autoHideMenuBar: true,
    webPreferences: {
      preload: join(import.meta.dirname, '../preload/index.cjs'),
      // The preload only needs `electron` itself, which a sandboxed preload can
      // still require — so there is nothing to buy by leaving Node open to it.
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      spellcheck: true,
      webviewTag: false
    }
  })

  win.once('ready-to-show', () => {
    // A zoom factor lives on the WebContents, so a window created later — the
    // macOS dock-activate path — would come up at 100% whatever the setting says.
    const scale = settings.get().appearance.uiScale
    if (scale !== 1) win.webContents.setZoomFactor(Math.min(2, Math.max(0.6, scale)))
    win.show()
  })

  attachContextMenu(win)

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) void shell.openExternal(url)
    return { action: 'deny' }
  })

  // The window only ever shows our own page; block any other navigation. That
  // includes other local files: a link in an answer, or a file dropped on the
  // window, must not end up where the preload hands out `window.rorbu`.
  win.webContents.on('will-navigate', (event, url) => {
    if (ownPage(url)) return
    event.preventDefault()
    if (/^https?:\/\//i.test(url)) void shell.openExternal(url)
  })

  // A crashed renderer used to leave an empty, dead window. Reload it — a few
  // times; a renderer that dies on every load would otherwise loop for good.
  let reloads = 0
  win.webContents.on('render-process-gone', (_event, details) => {
    console.error('[renderer] gone:', details.reason, `exit ${details.exitCode}`)
    if (details.reason === 'clean-exit' || win.isDestroyed()) return
    if (reloads < 3) {
      reloads++
      win.webContents.reload()
      return
    }
    void dialog
      .showMessageBox(win, {
        type: 'error',
        message: 'Rorbu’s window keeps crashing',
        detail: 'It was reloaded three times and crashed again each time. The logs folder has the details.',
        buttons: ['Reload', 'Open logs folder', 'Close window'],
        defaultId: 0,
        cancelId: 2
      })
      .then(({ response }) => {
        if (win.isDestroyed()) return
        if (response === 0) win.webContents.reload()
        else if (response === 1) void openLogsFolder()
        else win.close()
      })
  })
  win.webContents.on('did-finish-load', () => {
    // A load that holds for a minute has earned its retries back.
    setTimeout(() => {
      if (!win.isDestroyed() && !win.webContents.isCrashed()) reloads = 0
    }, 60_000).unref()
  })

  // On Windows and Linux the last window closing quits the app. With work
  // running, ask first — the local server, downloads and an agent run used to
  // end without a word. (macOS keeps running without a window anyway.)
  let closeConfirmed = false
  win.on('close', (event) => {
    if (platform === 'darwin' || quitting || closeConfirmed) return
    if (BrowserWindow.getAllWindows().length > 1) return
    const work = activeWork()
    if (!work.length) return
    event.preventDefault()
    void dialog
      .showMessageBox(win, {
        type: 'question',
        message: 'Quit Rorbu?',
        detail: `Closing the window quits Rorbu, and stops:\n• ${work.join('\n• ')}`,
        buttons: ['Quit', 'Keep running'],
        defaultId: 1,
        cancelId: 1
      })
      .then(({ response }) => {
        if (response !== 0 || win.isDestroyed()) return
        closeConfirmed = true
        win.close()
      })
  })

  // Sub-frames (design previews) only ever show a blob the renderer made. The
  // CSP's frame-src says the same; this is the second lock.
  win.webContents.on('will-frame-navigate', (event) => {
    if (event.isMainFrame) return
    const url = event.url
    if (/^(blob:|about:)/i.test(url)) return
    event.preventDefault()
  })

  const notifyMaximised = (): void => win.webContents.send('window:state', win.isMaximized())
  win.on('maximize', notifyMaximised)
  win.on('unmaximize', notifyMaximised)

  if (devRendererUrl) {
    void win.loadURL(devRendererUrl)
  } else {
    void win.loadFile(indexHtml)
  }

  return win
}

// No force_high_performance_gpu: on a hybrid laptop it kept the discrete GPU
// awake for drawing a chat window, and the VRAM the compositor took there was
// missing from the model. llama-server picks its GPU on its own.

// The same id as electron-builder's appId. Without it Windows groups the
// window under electron.exe in the taskbar, and native notifications have
// no app to belong to.
if (platform === 'win32') app.setAppUserModelId('io.github.aaronpxr.rorbu')

const singleInstance = app.requestSingleInstanceLock()
if (!singleInstance) {
  app.quit()
} else {
  app.on('second-instance', () => {
    // After ⌘W on macOS the app lives on without a window. A second launch then
    // reached a destroyed one, threw "Object has been destroyed", and showed
    // nothing; open a fresh window instead.
    if (!mainWindow || mainWindow.isDestroyed()) {
      if (app.isReady()) mainWindow = createWindow()
      return
    }
    if (mainWindow.isMinimized()) mainWindow.restore()
    mainWindow.focus()
  })

  void app.whenReady().then(() => {
    // The Appearance setting picks light, dark or the system's choice.
    watchAppearance()

    // A Finder-launched app has almost no PATH, and the agent would report
    // "command not found" for tools the user has installed. Asking the login
    // shell can take seconds on a heavy .zshrc, so start it here but do not
    // hold the window on it — everything that spawns awaits it in turn.
    void applyShellPath()

    // 'prevent-app-suspension' keeps the app running (no idle sleep, no App
    // Nap) but lets the display sleep: work goes on, the screen goes dark.
    setPowerBlocker({
      start: () => powerSaveBlocker.start('prevent-app-suspension'),
      stop: (id) => powerSaveBlocker.stop(id)
    })
    watchSleep()

    // A runtime an earlier run left behind (a crash, a force-quit) is still
    // holding its model in memory.
    void reapOrphanServers()

    // Electron grants every permission a page asks for unless told otherwise.
    // The renderer needs exactly one: writing to the clipboard (Copy buttons).
    // Camera, microphone, location, notifications from a rendered model reply
    // or a design preview are refused.
    const allowed = new Set(['clipboard-sanitized-write'])
    session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => callback(allowed.has(permission)))
    session.defaultSession.setPermissionCheckHandler((_wc, permission) => allowed.has(permission))

    // Before the first window, so no dictionary request goes out on the way up.
    applySpellcheck()
    settings.on('changed', applySpellcheck)

    registerIpc(ownPage)
    buildMenu()

    mainWindow = createWindow()

    // Warm the caches the first render needs, without blocking the window.
    // Downloads come back paused, so an interrupted 40 GB transfer still has a
    // row to press Resume on.
    downloader.restore()
    void models.rescan()
    void engine.probeExternal()
    // Quietly, and well after the window is up: a packaged build with an update
    // feed says so once; anything else does nothing at all.
    setTimeout(() => void checkForUpdates(false), 8000).unref()

    if (settings.get().server.enabled) {
      localServer.start().catch((err: Error) => console.error('[server]', err.message))
    }
    // Off unless the user turned it on; then it comes back with the app.
    void companion.sync(true)

    app.on('activate', () => {
      if (!BrowserWindow.getAllWindows().length) mainWindow = createWindow()
    })
  })

  app.on('child-process-gone', (_event, details) => {
    console.error('[process] gone:', details.type, details.reason, `exit ${details.exitCode}`, details.name ?? '')
  })

  app.on('window-all-closed', () => {
    if (platform !== 'darwin') app.quit()
  })

  app.on('before-quit', async (event) => {
    // A second ⌘Q while the first is still unwinding must not start over.
    if (quitting) return
    quitting = true
    event.preventDefault()
    // Whatever fails on the way out, the app still exits: without the
    // finally, one throw here left it running with no window.
    try {
      chatService.stopAll()
      agent.cancel()
      releaseHardwareProbes()
      settings.flush()
      // Shutting the runtime down cleanly is worth a few seconds — llama-server
      // is holding gigabytes — but nothing here is worth hanging the quit on.
      // Downloads are paused, not cancelled: a cancel deletes what has arrived.
      await Promise.race([
        Promise.all([
          downloader.suspendAll().catch(() => undefined),
          localServer.stop().catch(() => undefined),
          // Closes the phones' event streams and says goodbye over mDNS.
          companion.stop().catch(() => undefined),
          engine.shutdown().catch(() => undefined),
          // The embedding server is a second llama-server; it used to outlive
          // the app on macOS and Linux, one more with every launch.
          embedder.stop().catch(() => undefined)
        ]),
        new Promise((resolve) => setTimeout(resolve, 6000))
      ])
      // Last, after the stopped answers above have saved what they had: a
      // write that failed earlier and is waiting on its retry timer would
      // otherwise be lost with the process.
      chats.flush()
      models.flush()
    } catch (err) {
      console.error('[quit]', (err as Error).message)
    } finally {
      app.exit(0)
    }
  })
}

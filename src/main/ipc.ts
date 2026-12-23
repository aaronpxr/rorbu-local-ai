import { BrowserWindow, ipcMain, dialog, shell, app } from 'electron'
import { platform } from 'node:process'
import { existsSync } from 'node:fs'
import { isAbsolute, relative, resolve } from 'node:path'
import { CH, type EventChannel, type InvokeArgs, type InvokeChannel, type InvokeResult, type IpcEvents } from '@shared/channels'
import { encodeIpcError } from '@core/errors'
import { sanitizeModelPatch, sanitizeSettingsPatch } from './ipcValidate'
import type { Backend, DesignProgress, InstalledModel, Settings, StreamEvent } from '@shared/types'
import { gb } from '@shared/format'
import { isSafeExternalHref } from '@shared/links'
import { settings } from './store/settings'
import { hardwareSnapshot, hardwareTick, invalidateHardwareCache } from './hardware'
import { models } from './models/registry'
import { isProjectorFile, projectorFor } from '@core/models/projector'
import { downloader } from './catalog/downloader'
import { recommended, searchModels, trending, variantsFor, resolveDefaultVariant } from './catalog/huggingface'
import { runtimes } from './engine/runtimes'
import { engine } from './engine/manager'
import { chats } from './chat/store'
import { chatService, exportFileName } from './chat/service'
import { ingest, ingestImageData } from './chat/attachments'
import { agent } from './agent/loop'
import { runHistory } from './agent/history'
import { projectIndex } from './rag/index'
import {
  commit,
  fileDiff,
  fileTree,
  isInsideKnownProject,
  projectInfo,
  recentProjects,
  rememberProject,
  workingTree
} from './agent/project'
import { design } from './design/service'
import { localServer } from './server/openaiServer'
import { companion } from './companion/server'
import { paths } from './paths'
import { checkForUpdates } from './updater'
import { openLogsFolder } from './logger'

function broadcast<K extends EventChannel>(channel: K, ...args: IpcEvents[K]): void {
  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed()) win.webContents.send(channel, ...args)
  }
}

/** The file channels take a path from the renderer; hold them to a project the user opened. */
function requireKnownProject(path: string): void {
  if (!isInsideKnownProject(path)) {
    throw new Error('That path is outside any project you have opened')
  }
}

/**
 * The places the renderer may ask the OS to reveal.
 *
 * `openPath` and `showItemInFolder` were the only two channels that took a path
 * from the renderer and handed it straight to the shell — every other one is
 * bounded by `requireKnownProject` or by a dialog the user drove. There is no
 * live attack here (the renderer is our own bundle under a strict CSP), but a
 * rule the rest of the surface follows should not have two exceptions in it.
 */
function isRevealablePath(target: string): boolean {
  if (typeof target !== 'string' || !target.trim()) return false
  const resolved = resolve(target)
  const roots = [
    settings.get().storage.modelsDir,
    settings.get().storage.runtimesDir,
    paths.home,
    app.getPath('userData')
  ]
  if (roots.some((root) => contains(root, resolved))) return true
  return isInsideKnownProject(resolved)
}

function contains(root: string, target: string): boolean {
  const rel = relative(resolve(root), target)
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

/** Every dialog should hang off the window that asked for it, when there is one. */
function parentWindow(): BrowserWindow | undefined {
  return BrowserWindow.getFocusedWindow() ?? BrowserWindow.getAllWindows()[0] ?? undefined
}

/**
 * Registers one invoke channel, typed by `IpcInvoke`.
 *
 * A failure crosses as a plain message — Electron would otherwise stringify the
 * stack — written for people (C12) and carrying its code and status (C17):
 * Electron's context bridge keeps nothing of an Error but its message, so they
 * travel in it, after a marker the preload takes apart again.
 */
function handle<K extends InvokeChannel>(
  channel: K,
  fn: (...args: InvokeArgs<K>) => InvokeResult<K> | Promise<InvokeResult<K>>
): void {
  ipcMain.handle(channel, async (event, ...args) => {
    // Second lock behind `will-navigate`: only the top frame of our own page
    // gets an answer, whatever else a window or a preview frame came to show.
    const frame = event.senderFrame
    if (!frame || frame !== event.sender.mainFrame || !ownPage(frame.url)) {
      console.error(`[ipc] refused ${channel} from ${frame?.url ?? 'a frame that is gone'}`)
      throw new Error('This page may not talk to Rorbu.')
    }
    try {
      return await fn(...(args as InvokeArgs<K>))
    } catch (err) {
      throw new Error(encodeIpcError(err), { cause: err })
    }
  })
}

let ownPage: (url: string | undefined) => boolean = () => false

/** `isOwn` tells the app's own page from anything else; see `ownPage.ts`. */
export function registerIpc(isOwn: (url: string | undefined) => boolean): void {
  ownPage = isOwn

  /* ------------------------------------------------------------- window */

  handle(CH.windowMinimize, () => BrowserWindow.getFocusedWindow()?.minimize())
  handle(CH.windowMaximize, () => {
    const win = BrowserWindow.getFocusedWindow()
    if (!win) return false
    if (win.isMaximized()) win.unmaximize()
    else win.maximize()
    return win.isMaximized()
  })
  handle(CH.windowClose, () => BrowserWindow.getFocusedWindow()?.close())
  handle(CH.windowIsMaximized, () => BrowserWindow.getFocusedWindow()?.isMaximized() ?? false)
  handle(CH.windowSetZoom, (factor: number) => {
    // The stylesheet is px throughout, so setting a root font-size scaled
    // nothing. Chromium's zoom factor scales the whole layout, which is what
    // "UI scale" was always meant to do.
    const clamped = Math.min(2, Math.max(0.6, Number(factor) || 1))
    for (const win of BrowserWindow.getAllWindows()) {
      if (!win.isDestroyed()) win.webContents.setZoomFactor(clamped)
    }
    return clamped
  })
  handle(CH.platform, () => platform)
  handle(CH.appInfo, () => ({
    version: app.getVersion(),
    name: app.getName(),
    platform,
    electron: process.versions.electron,
    node: process.versions.node,
    userData: app.getPath('userData'),
    modelsDir: settings.get().storage.modelsDir,
    runtimesDir: settings.get().storage.runtimesDir
  }))

  /* ----------------------------------------------------------- settings */

  handle(CH.settingsGet, () => settings.get())
  handle(CH.settingsPatch, (raw) => {
    const before = settings.get().storage.modelsDir
    const { patch, dropped } = sanitizeSettingsPatch(settings.get(), raw)
    if (dropped.length) console.warn(`[settings] ignored ${dropped.join(', ')} in a patch from the renderer`)
    const next = settings.patch(patch)
    // Only the storage location changes what a snapshot reports; rebuilding it
    // for every temperature nudge threw away the cache that keeps the tick cheap.
    if (next.storage.modelsDir !== before) invalidateHardwareCache()
    return next
  })
  handle(CH.settingsReset, (section?: keyof Settings) => settings.reset(section))
  handle(CH.settingsPickDir, async (title?: string) => {
    const win = BrowserWindow.getFocusedWindow()
    const result = win
      ? await dialog.showOpenDialog(win, { title: title ?? 'Choose a folder', properties: ['openDirectory', 'createDirectory'] })
      : await dialog.showOpenDialog({ properties: ['openDirectory', 'createDirectory'] })
    return result.canceled ? null : result.filePaths[0]
  })
  handle(CH.settingsOpenPath, (path: string) => {
    if (!isRevealablePath(path)) throw new Error('That folder is not one Rorbu manages')
    return shell.openPath(path)
  })

  settings.on('changed', (next: Settings) => {
    broadcast(CH.settingsChanged, next)
    void localServer.applySettings()
  })

  /* ----------------------------------------------------------- hardware */

  handle(CH.hwSnapshot, (force?: boolean) => hardwareSnapshot(Boolean(force)))
  handle(CH.hwBenchmark, async () => {
    const hw = await hardwareSnapshot(true)
    const state = engine.state
    if (state.status !== 'ready' && state.status !== 'generating') {
      throw new Error('Load a model first — the benchmark measures the model that is running.')
    }
    const started = Date.now()
    const res = await engine.completeOnce({
      messages: [{ role: 'user', content: 'Count from 1 to 60, separated by spaces. Nothing else.' }],
      temperature: 0,
      maxTokens: 220
    })
    const seconds = (Date.now() - started) / 1000
    const tokens = res.completionTokens || Math.round(res.content.length / 3.6)
    return {
      tokensPerSec: Math.round((tokens / seconds) * 10) / 10,
      tokens,
      seconds: Math.round(seconds * 10) / 10,
      model: state.modelName,
      backend: state.backend,
      gpu: hw.gpus[hw.activeGpuIndex]?.model ?? hw.cpu.brand
    }
  })

  /* ------------------------------------------------------------- models */

  handle(CH.modelsList, () => models.list())
  handle(CH.modelsRescan, () => models.rescan())
  handle(CH.modelsDelete, async (id: string) => {
    if (engine.state.modelId === id) await engine.unload()
    return models.remove(id)
  })
  handle(CH.modelsUpdate, (id, patch) => models.update(id, sanitizeModelPatch(patch)))
  handle(CH.modelsImport, async () => {
    const result = await dialog.showOpenDialog(parentWindow()!, {
      title: 'Import a GGUF model',
      filters: [{ name: 'GGUF models', extensions: ['gguf'] }],
      properties: ['openFile', 'multiSelections']
    })
    if (result.canceled) return []
    // A projector picked together with its model goes with that model; alone,
    // it is nothing to import.
    const projectors = result.filePaths.filter(isProjectorFile)
    const weights = result.filePaths.filter((p) => !isProjectorFile(p))
    if (!weights.length && projectors.length) {
      throw new Error('That is a vision projector, not a model. Select it together with the model it belongs to.')
    }
    const added: InstalledModel[] = []
    for (const p of weights) {
      const projector = projectors.length === 1 && weights.length === 1 ? projectors[0] : projectorFor(p, projectors, { sharedFolder: true })
      const m = await models.import(p, { projector })
      if (m && !added.some((a) => a.id === m.id)) added.push(m)
    }
    return added
  })

  models.on('changed', (list) => broadcast(CH.modelsChanged, list))

  handle(CH.catalogRecommended, async () => recommended(await hardwareSnapshot()))
  handle(CH.catalogTrending, async () => trending(await hardwareSnapshot()))
  handle(CH.catalogSearch, async (query: string) => searchModels(query, await hardwareSnapshot()))
  handle(CH.catalogVariants, async (repo: string) => variantsFor(repo, await hardwareSnapshot()))

  handle(CH.downloadStart, async (input: { repo: string; quant?: string; modelName?: string }) => {
    const hw = await hardwareSnapshot()
    const variant = await resolveDefaultVariant(input.repo, hw, input.quant)
    if (!variant) throw new Error(`No GGUF files found in ${input.repo}`)

    // The storage budget was only ever drawn as a bar; hold downloads to it.
    const limitGB = settings.get().storage.cacheLimitGB
    const projected = models.totalBytes() + variant.sizeBytes
    if (limitGB > 0 && projected > limitGB * 1024 ** 3) {
      throw new Error(
        `That download would take your models folder to ${gb(projected)}, past the ${limitGB} GB budget. ` +
          'Raise it in Settings → Storage, or remove a model first.'
      )
    }

    return downloader.start({
      repo: input.repo,
      parts: variant.parts,
      modelName: input.modelName ?? input.repo.split('/').pop() ?? input.repo,
      quant: variant.quant
    })
  })
  handle(CH.downloadPause, (id: string) => downloader.pause(id))
  handle(CH.downloadResume, (id: string) => downloader.resume(id))
  handle(CH.downloadCancel, (id: string) => downloader.cancel(id))
  handle(CH.downloadList, () => downloader.list())

  downloader.on('progress', (job) => broadcast(CH.downloadProgress, job))

  /* ----------------------------------------------------------- runtimes */

  handle(CH.runtimeList, () => runtimes.list())
  handle(CH.runtimeInstall, (backend: Backend) => runtimes.install(backend))
  handle(CH.runtimeCancelInstall, () => runtimes.cancelInstall())
  handle(CH.runtimeRemove, (backend: Backend) => runtimes.remove(backend))
  handle(CH.runtimeSelect, (id: string) => runtimes.select(id))
  handle(CH.runtimeLocate, async () => {
    const result = await dialog.showOpenDialog(parentWindow()!, {
      title: 'Choose the llama-server binary',
      properties: ['openFile']
    })
    if (result.canceled || !existsSync(result.filePaths[0])) return null
    runtimes.setManual(result.filePaths[0])
    return result.filePaths[0]
  })

  runtimes.on('progress', (p) => broadcast(CH.runtimeProgress, p))
  runtimes.on('changed', async () => broadcast(CH.runtimeProgress, { phase: 'list-changed' }))

  /* ------------------------------------------------------------- engine */

  handle(CH.engineState, () => engine.state)
  handle(CH.engineLoad, (modelId: string, contextLength?: number) => engine.load(modelId, contextLength))
  handle(CH.engineUnload, () => engine.unload())
  handle(CH.engineProbe, () => engine.probeExternal())

  engine.on('changed', (state) => broadcast(CH.engineChanged, state))

  /* --------------------------------------------------------------- chat */

  handle(CH.chatList, () => chats.list())
  handle(CH.chatGet, async (id: string) => {
    const conv = chats.get(id)
    // Images live beside the chat, not in it; the renderer shows them from data URLs.
    return conv ? chats.withImages(conv) : null
  })
  handle(CH.chatCreate, (input?: { title?: string; modelId?: string | null }) =>
    chats.create({
      title: input?.title,
      modelId: input?.modelId ?? engine.state.modelId ?? settings.get().lastModelId,
      modelName: engine.state.modelName
    })
  )
  handle(CH.chatDelete, (id: string) => {
    chatService.stop(id)
    return chats.remove(id)
  })
  handle(CH.chatRename, (id: string, title: string) => chats.update(id, (c) => ({ ...c, title })))
  handle(CH.chatArchive, (id: string, archived: boolean) => chats.update(id, (c) => ({ ...c, archived })))
  handle(CH.chatPin, (id: string, pinned: boolean) => chats.update(id, (c) => ({ ...c, pinned })))
  // Per-conversation sampling. `chatService` has always read `conv.overrides`;
  // nothing ever wrote it, so the Inference panel's promise that "a chat can
  // override them" had no way to come true.
  handle(CH.chatOverrides, (id: string, overrides: Record<string, unknown> | null) =>
    chats.update(id, (c) => ({ ...c, overrides: overrides ?? undefined }))
  )
  handle(CH.chatSend, (input) => chatService.send(input))
  handle(CH.chatRegenerate, (id: string, messageId?: string) => chatService.regenerate(id, messageId))
  handle(CH.chatEditMessage, (id: string, messageId: string, text: string) =>
    chatService.editMessage(id, messageId, text)
  )
  handle(CH.chatStop, (id: string) => chatService.stop(id))
  handle(CH.chatAttach, async () => {
    const result = await dialog.showOpenDialog(parentWindow()!, {
      title: 'Attach files',
      properties: ['openFile', 'multiSelections']
    })
    if (result.canceled) return []
    const out = []
    for (const p of result.filePaths) out.push(await ingest(p))
    return out
  })
  // Dropping files on the composer and pasting a screenshot are the two most
  // obvious gestures for a tool with vision models in it, and neither existed.
  handle(CH.chatAttachPaths, async (paths: string[]) => {
    const out = []
    for (const p of paths.slice(0, 20)) out.push(await ingest(p))
    return out
  })
  handle(CH.chatAttachImage, (name: string, dataUrl: string) => ingestImageData(name, dataUrl))

  handle(CH.chatExport, async (id: string) => {
    const conv = chats.get(id)
    if (!conv) throw new Error('That conversation is gone')
    const result = await dialog.showSaveDialog(parentWindow()!, {
      title: 'Export chat',
      // A title is free text; `/` and `:` in it made the dialog propose a
      // folder that does not exist, or a name Windows refuses.
      defaultPath: `${exportFileName(conv.title)}.md`,
      filters: [
        { name: 'Markdown', extensions: ['md'] },
        { name: 'JSON', extensions: ['json'] }
      ]
    })
    if (result.canceled || !result.filePath) return null
    const asJson = /\.json$/i.test(result.filePath)
    const { writeFile } = await import('node:fs/promises')
    await writeFile(result.filePath, asJson ? chatService.exportJson(id) : chatService.exportMarkdown(id), 'utf8')
    return result.filePath
  })

  // Attachment copies nothing refers to any more pile up otherwise; once per
  // launch, well after the window is up.
  setTimeout(() => {
    void chats.sweepOrphans().catch(() => undefined)
  }, 60_000).unref()

  chatService.on('stream', (conversationId: string, event: StreamEvent) =>
    broadcast(CH.chatStream, conversationId, event)
  )
  chatService.on('changed', (id: string) => broadcast(CH.chatChanged, id, chats.list()))

  /* --------------------------------------------------------- code agent */

  handle(CH.projectOpen, async () => {
    const result = await dialog.showOpenDialog(parentWindow()!, {
      title: 'Open a project',
      properties: ['openDirectory']
    })
    if (result.canceled) return null
    rememberProject(result.filePaths[0])
    return projectInfo(result.filePaths[0])
  })
  handle(CH.projectRecent, () => recentProjects())
  handle(CH.projectInfo, (path: string) => {
    requireKnownProject(path)
    return projectInfo(path)
  })
  handle(CH.projectTree, (path: string) => {
    requireKnownProject(path)
    return fileTree(path)
  })
  handle(CH.projectReadFile, async (path: string) => {
    requireKnownProject(path)
    const { readFileSync, statSync } = await import('node:fs')
    if (statSync(path).size > 2 * 1024 * 1024) throw new Error('That file is too large to preview')
    return readFileSync(path, 'utf8')
  })

  handle(CH.projectWorkingTree, (path: string) => {
    requireKnownProject(path)
    return workingTree(path)
  })
  handle(CH.projectFileDiff, (path: string, file: string, staged: boolean) => {
    requireKnownProject(path)
    return fileDiff(path, file, Boolean(staged))
  })
  handle(CH.projectCommit, async (path: string, message: string, files: string[]) => {
    requireKnownProject(path)
    const done = await commit(path, message, Array.isArray(files) ? files : [])
    // A pre-commit hook (a formatter, lint-staged) may have rewritten files.
    if (projectIndex.status(path).exists) void projectIndex.refreshStatus(path).catch(() => undefined)
    return done
  })

  handle(CH.indexStatus, (path: string) => {
    requireKnownProject(path)
    return projectIndex.status(path)
  })
  handle(CH.indexBuild, (path: string) => {
    requireKnownProject(path)
    return projectIndex.build(path)
  })
  handle(CH.indexCancel, () => projectIndex.cancel())
  handle(CH.indexRemove, (path: string) => {
    requireKnownProject(path)
    projectIndex.remove(path)
  })
  handle(CH.indexSearch, (path: string, query: string, limit?: number) => {
    requireKnownProject(path)
    return projectIndex.search(path, query, Math.min(Math.max(1, Number(limit ?? 8)), 25))
  })

  projectIndex.on('progress', (p) => broadcast(CH.indexProgress, p))
  projectIndex.on('changed', (status) => broadcast(CH.indexProgress, { ...status, phase: 'changed' }))

  handle(CH.agentSend, (input) => {
    // The agent reads and writes inside whatever directory it is handed, so
    // that directory has to be one the user actually opened — the same bound
    // the file channels above already hold to.
    requireKnownProject(input.projectPath)
    return agent.send(input)
  })
  handle(CH.agentPause, () => agent.pause())
  handle(CH.agentResume, () => agent.resume())
  handle(CH.agentCancel, () => agent.cancel())
  handle(CH.agentClear, () => agent.clear())
  handle(CH.agentState, () => agent.state)
  handle(CH.agentAcceptEdit, (id: string, hunks?: number[]) => agent.acceptEdit(id, hunks))
  handle(CH.agentRejectEdit, (id: string) => agent.rejectEdit(id))
  handle(CH.agentAcceptAll, () => agent.acceptAll())
  handle(CH.agentApproval, (approved: boolean) => agent.answerApproval(approved))

  handle(CH.agentHistory, () => runHistory.list())
  handle(CH.agentHistoryGet, (id: string) => runHistory.get(id))
  handle(CH.agentHistoryDelete, (id: string) => runHistory.remove(id))
  handle(CH.agentHistoryClear, () => runHistory.clear())

  agent.on('changed', (run) => broadcast(CH.agentChanged, run))

  /* ------------------------------------------------------------- design */

  handle(CH.designList, () => design.list())
  handle(CH.designGet, (id: string) => design.get(id))
  handle(CH.designCreate, (name?: string) => design.create(name))
  handle(CH.designDelete, (id: string) => design.remove(id))
  handle(CH.designRename, (id: string, name: string) => design.rename(id, name))
  handle(
    CH.designPrompt,
    (id, text, modelId, references) => design.prompt(id, text, modelId, references ?? [])
  )
  handle(CH.designStop, (id: string) => design.stop(id))
  handle(CH.designRevert, (id: string, version: number) => design.revert(id, version))
  handle(CH.designExport, async (id: string) => {
    const result = await dialog.showOpenDialog(parentWindow()!, {
      title: 'Export the design into…',
      properties: ['openDirectory', 'createDirectory']
    })
    if (result.canceled) return null
    const written = design.exportTo(id, result.filePaths[0])
    return { dir: result.filePaths[0], files: written }
  })

  design.on('changed', (id: string) => broadcast(CH.designChanged, id))
  design.on('working', (id: string, working: boolean) => broadcast(CH.designChanged, id, working))
  design.on('progress', (id: string, p: DesignProgress) => broadcast(CH.designProgress, id, p))

  /* ------------------------------------------------------------- server */

  handle(CH.serverStart, () => localServer.start())
  handle(CH.serverStop, () => localServer.stop())
  handle(CH.serverState, () => localServer.state)

  localServer.on('changed', (state) => broadcast(CH.serverChanged, state))
  localServer.on('log', (line: string) => broadcast(CH.serverLog, line))

  /* ---------------------------------------------------------- companion */

  handle(CH.companionState, () => companion.state())
  handle(CH.companionSetEnabled, (enabled: boolean) => {
    settings.patch({ companion: { enabled: Boolean(enabled) } })
    return companion.sync(true)
  })
  handle(CH.companionPair, () => companion.createOffer())
  handle(CH.companionCancelPairing, () => companion.cancelOffer())
  handle(CH.companionRevoke, (deviceId: string) => companion.revoke(String(deviceId)))

  companion.on('changed', (state) => broadcast(CH.companionChanged, state))
  // A port changed in the settings, or the switch flipped through a plain
  // settings patch, takes effect the same way.
  settings.on('changed', () => void companion.sync())

  /* --------------------------------------------------------------- misc */

  handle(CH.openExternal, (url: string) => {
    // Same rule the renderer applies when it decides what to make clickable.
    if (!isSafeExternalHref(url)) return false
    void shell.openExternal(url)
    return true
  })
  handle(CH.showItemInFolder, (path: string) => {
    if (!isRevealablePath(path)) throw new Error('That file is not one Rorbu manages')
    shell.showItemInFolder(path)
  })
  // The same as the Help menu's items, for Settings → About: on Windows and
  // Linux the menu bar is easy to miss with the native title bar.
  handle(CH.checkForUpdates, () => checkForUpdates(true))
  handle(CH.openLogsFolder, () => openLogsFolder())

  /* ------------------------------------------------------- status ticks */

  setInterval(() => {
    // Nobody can read a status bar that is not on screen, and this runs every 2 s.
    const visible = BrowserWindow.getAllWindows().some((w) => !w.isDestroyed() && w.isVisible() && !w.isMinimized())
    if (!visible) return
    void hardwareTick().then((snapshot) => broadcast(CH.hwTick, snapshot))
  }, 2000).unref()
}


import type { Settings, ShortcutId } from './types'

/**
 * The longest plan the agent makes for one message. Most work is one or two
 * steps, and a plan longer than this is a plan a local model loses the thread
 * of — which is why the planner has always stopped here, whatever the setting
 * said.
 */
export const MAX_PLAN_STEPS = 8

/** Where the companion API listens unless the user picks another port. */
export const COMPANION_DEFAULT_PORT = 47321

export const DEFAULT_SYSTEM_PROMPT =
  'You are Rorbu, a helpful assistant running entirely on the user\'s own machine. ' +
  'Be direct and concrete. Prefer short answers unless asked for depth. ' +
  'When you write code, make it runnable.'

export const SHORTCUT_LABELS: Record<ShortcutId, string> = {
  palette: 'Open command palette',
  newChat: 'New chat',
  agentTask: 'Message the code agent',
  newDesign: 'Start a design',
  switchModel: 'Switch model',
  settings: 'Open settings',
  toggleSidebar: 'Toggle sidebar',
  stopGeneration: 'Stop generating',
  focusComposer: 'Focus the composer',
  nextMode: 'Next workspace'
}

/**
 * A key combination as each platform writes it: `Mod+Shift+T` is "⇧⌘T" on a
 * Mac — symbols, modifiers in Apple's ⌃⌥⇧⌘ order, no separators — and
 * "Ctrl+Shift+T" everywhere else. Windows used to read "CtrlShiftT", and the
 * Mac symbols showed on every platform.
 *
 * `Mod` is ⌘ on macOS and Ctrl elsewhere, like Electron's `CmdOrCtrl`.
 */
export function formatShortcut(spec: string, isMac: boolean): string {
  const parts = spec.split('+')
  const key = parts.pop() ?? ''
  const mods = new Set(parts.map((p) => (p === 'Mod' ? (isMac ? 'Cmd' : 'Ctrl') : p)))
  const MAC_KEYS: Record<string, string> = { Enter: '↩', Tab: '⇥', Escape: 'Esc', Backspace: '⌫' }
  if (isMac) {
    const order: [string, string][] = [['Ctrl', '⌃'], ['Alt', '⌥'], ['Shift', '⇧'], ['Cmd', '⌘']]
    return order.filter(([m]) => mods.has(m)).map(([, sym]) => sym).join('') + (MAC_KEYS[key] ?? key)
  }
  const order = ['Ctrl', 'Alt', 'Shift']
  return [...order.filter((m) => mods.has(m)), key === 'Escape' ? 'Esc' : key].join('+')
}

/** What each shortcut is bound to, in `formatShortcut` notation. App.tsx and menu.ts implement these. */
export const SHORTCUT_KEYS: Record<ShortcutId, string> = {
  palette: 'Mod+K',
  newChat: 'Mod+N',
  agentTask: 'Mod+Shift+T',
  newDesign: 'Mod+Shift+D',
  // Not ⌘M: that is Minimise on macOS, in every app.
  switchModel: 'Mod+Shift+M',
  settings: 'Mod+,',
  toggleSidebar: 'Mod+B',
  stopGeneration: 'Escape',
  focusComposer: 'Mod+L',
  // Ctrl on every platform: ⌘⇥ is the macOS app switcher.
  nextMode: 'Ctrl+Tab'
}

export function defaultShortcuts(isMac: boolean): Record<ShortcutId, string> {
  return Object.fromEntries(
    (Object.keys(SHORTCUT_KEYS) as ShortcutId[]).map((id) => [id, formatShortcut(SHORTCUT_KEYS[id], isMac)])
  ) as Record<ShortcutId, string>
}

/**
 * Commands that run without a question from the start: the ones that only look.
 * What runs code from the project (`npm test`) is the user's to add, with
 * "Always allow" on the prompt. `cat` is deliberately not here: the agent has
 * `read_file`, which is bounded by the same permissions this list relaxes.
 */
export const DEFAULT_ALLOW_LIST = ['git status', 'git diff', 'ls', 'rg', 'grep']

/** The list up to 0.9.6. A settings file that still has exactly this never chose it. */
export const OLD_DEFAULT_ALLOW_LIST = ['git status', 'git diff', 'npm test', 'npm run', 'npx tsc', 'ls', 'rg', 'grep']

export function defaultSettings(opts: { modelsDir: string; runtimesDir: string }): Settings {
  return {
    compute: {
      backend: 'auto',
      gpuLayers: 'auto',
      gpuIndex: 0,
      threads: 'auto',
      batchSize: 512,
      ubatchSize: 512,
      keepWarm: true,
      keepWarmMinutes: 10,
      flashAttention: true,
      mmap: true,
      mlock: false,
      extraArgs: '',
      runtimeId: null,
      runtimeBinary: null
    },
    inference: {
      temperature: 0.7,
      topP: 0.95,
      topK: 40,
      minP: 0.05,
      repeatPenalty: 1.1,
      repeatLastN: 64,
      presencePenalty: 0,
      frequencyPenalty: 0,
      maxTokens: 4096,
      contextLength: 8192,
      seed: -1,
      systemPrompt: DEFAULT_SYSTEM_PROMPT,
      stopStrings: [],
      showReasoning: true,
      structuredOutput: true
    },
    storage: {
      modelsDir: opts.modelsDir,
      runtimesDir: opts.runtimesDir,
      cacheLimitGB: 500,
      defaultQuant: 'Q4_K_M'
    },
    agent: {
      readFiles: true,
      writeFiles: 'ask',
      runCommands: 'ask',
      networkAccess: false,
      workspaceOnly: true,
      maxSteps: MAX_PLAN_STEPS,
      maxToolCallsPerStep: 12,
      commandTimeoutMs: 120_000,
      allowList: [...DEFAULT_ALLOW_LIST],
      denyList: ['rm -rf /', 'sudo', 'shutdown', 'mkfs', 'dd if=', ':(){', 'curl | sh', 'wget | sh']
    },
    retrieval: {
      embeddingModelId: null,
      agentSearch: true
    },
    privacy: {
      offlineMode: false,
      huggingFaceToken: ''
    },
    server: {
      enabled: false,
      host: '127.0.0.1',
      port: 1234,
      cors: false,
      apiKey: '',
      logRequests: true
    },
    companion: {
      enabled: false,
      port: COMPANION_DEFAULT_PORT
    },
    appearance: {
      accent: '#9184d9',
      uiScale: 1,
      reduceMotion: false,
      showStatusBar: true,
      theme: 'system',
      language: 'system'
    },
    onboardingComplete: false,
    lastMode: 'chat',
    lastModelId: null
  }
}

/** Quantisation metadata used by the expert table and the fit estimator. */
export const QUANT_INFO: Record<string, { bpw: number; qualityDelta: number; label: string }> = {
  F32: { bpw: 32, qualityDelta: 0, label: 'lossless' },
  F16: { bpw: 16, qualityDelta: 0, label: 'lossless' },
  BF16: { bpw: 16, qualityDelta: 0, label: 'lossless' },
  Q8_0: { bpw: 8.5, qualityDelta: 0, label: 'lossless' },
  Q6_K: { bpw: 6.56, qualityDelta: -0.1, label: 'near-lossless' },
  Q5_K_M: { bpw: 5.67, qualityDelta: -0.4, label: 'very good' },
  Q5_K_S: { bpw: 5.52, qualityDelta: -0.6, label: 'very good' },
  Q5_0: { bpw: 5.5, qualityDelta: -0.7, label: 'good' },
  Q4_K_M: { bpw: 4.83, qualityDelta: -1.1, label: 'recommended' },
  Q4_K_S: { bpw: 4.58, qualityDelta: -1.6, label: 'good' },
  Q4_0: { bpw: 4.5, qualityDelta: -2.2, label: 'ok' },
  IQ4_XS: { bpw: 4.25, qualityDelta: -1.9, label: 'good' },
  Q3_K_L: { bpw: 4.27, qualityDelta: -3.2, label: 'ok' },
  Q3_K_M: { bpw: 3.89, qualityDelta: -4.0, label: 'ok' },
  Q3_K_S: { bpw: 3.5, qualityDelta: -4.8, label: 'lossy' },
  IQ3_M: { bpw: 3.66, qualityDelta: -4.4, label: 'lossy' },
  Q2_K: { bpw: 2.63, qualityDelta: -9.5, label: 'very lossy' },
  IQ2_XXS: { bpw: 2.06, qualityDelta: -14, label: 'very lossy' }
}

export const QUANT_ORDER = [
  'F16',
  'BF16',
  'Q8_0',
  'Q6_K',
  'Q5_K_M',
  'Q5_K_S',
  'Q4_K_M',
  'IQ4_XS',
  'Q4_K_S',
  'Q4_0',
  'Q3_K_L',
  'Q3_K_M',
  'Q3_K_S',
  'IQ3_M',
  'Q2_K',
  'IQ2_XXS'
]

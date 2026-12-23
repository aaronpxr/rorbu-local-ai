import { EventEmitter } from 'node:events'
import type { Settings } from '@shared/types'
import { DEFAULT_ALLOW_LIST, defaultSettings, MAX_PLAN_STEPS, OLD_DEFAULT_ALLOW_LIST } from '@shared/defaults'
import { paths } from '../paths'
import { JsonFile, deepMerge } from './jsonStore'

/**
 * Brings a settings file written by an older build up to the current shape,
 * keeping what each choice actually did.
 *
 * - `agent.autoApply` was a second switch for what `writeFiles` already said.
 *   Together they were four states for three behaviours: "Always" without
 *   auto-apply still staged every edit for review, and auto-apply turned "Ask
 *   first" into writing straight to disk. Now `writeFiles` alone says it.
 * - `agent.maxSteps` went up to 40 while the planner never used more than
 *   `MAX_PLAN_STEPS`.
 * - `agent.allowList` started out with commands that run the project's own code.
 *   A list nobody touched becomes the new default; an edited one stays.
 * - `appearance.theme` and `appearance.language` are new; a file from before
 *   them gets the defaults from the merge, and a value this build does not know
 *   (hand-edited, or from a newer build) falls back to following the system
 *   rather than leaving the window in a scheme or language it cannot draw.
 */
export function migrateSettings<T>(stored: T): T {
  const appearance = (stored as { appearance?: Record<string, unknown> } | null)?.appearance
  if (appearance && typeof appearance === 'object') {
    const fixed: Record<string, unknown> = { ...appearance }
    if ('theme' in fixed && !['system', 'light', 'dark'].includes(fixed.theme as string)) fixed.theme = 'system'
    if ('language' in fixed && !['system', 'en', 'de'].includes(fixed.language as string)) fixed.language = 'system'
    stored = { ...(stored as object), appearance: fixed } as T
  }
  const agent = (stored as { agent?: Record<string, unknown> } | null)?.agent
  if (!agent || typeof agent !== 'object') return stored
  const next: Record<string, unknown> = { ...agent }
  if ('autoApply' in next) {
    if (next.writeFiles !== 'never') {
      next.writeFiles = next.autoApply === true ? 'always' : next.writeFiles === 'always' ? 'ask' : next.writeFiles
    }
    delete next.autoApply
  }
  if (typeof next.maxSteps === 'number') {
    next.maxSteps = Math.min(MAX_PLAN_STEPS, Math.max(1, Math.round(next.maxSteps)))
  }
  if (Array.isArray(next.allowList) && next.allowList.join('\n') === OLD_DEFAULT_ALLOW_LIST.join('\n')) {
    next.allowList = [...DEFAULT_ALLOW_LIST]
  }
  return { ...(stored as object), agent: next } as T
}

class SettingsStore extends EventEmitter {
  private file: JsonFile<Settings> | null = null

  private get store(): JsonFile<Settings> {
    if (!this.file) {
      this.file = new JsonFile<Settings>(paths.settingsFile(), () =>
        defaultSettings({ modelsDir: paths.models, runtimesDir: paths.runtimes })
      )
    }
    return this.file
  }

  get(): Settings {
    // Merge over defaults so a settings file written by an older version still
    // has every key the current build expects.
    const defaults = defaultSettings({ modelsDir: paths.models, runtimesDir: paths.runtimes })
    return deepMerge(defaults, migrateSettings(this.store.read()), defaults)
  }

  /**
   * Merges `patch` over the current settings. A field whose default is `null`
   * (`lastModelId`, `compute.runtimeId`, …) can be set back to `null`; any
   * other `null` is ignored — see `deepMerge`.
   */
  patch(patch: Partial<Settings> | Record<string, unknown>): Settings {
    const defaults = defaultSettings({ modelsDir: paths.models, runtimesDir: paths.runtimes })
    const next = deepMerge(this.get(), patch, defaults)
    this.store.write(next)
    this.emit('changed', next)
    return next
  }

  reset(section?: keyof Settings): Settings {
    const defaults = defaultSettings({ modelsDir: paths.models, runtimesDir: paths.runtimes })
    const next = section ? { ...this.get(), [section]: defaults[section] } : defaults
    this.store.write(next as Settings)
    this.emit('changed', next)
    return next as Settings
  }

  flush(): void {
    this.file?.writeNow()
  }
}

export const settings = new SettingsStore()

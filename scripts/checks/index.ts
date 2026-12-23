import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { run as agent } from './agent'
import { run as companion } from './companion'
import { run as content } from './content'
import { run as engine } from './engine'
import { run as guards } from './guards'
import { run as ideas } from './ideas'
import { run as interfaceChecks } from './interface'

const AREAS: Record<string, (dir: string) => Promise<void>> = {
  guards,
  agent,
  engine,
  content,
  interface: interfaceChecks,
  companion,
  ideas
}

/**
 * The checks that live in files of their own, one per area of the app. New ones
 * go here rather than into `selftest.ts`, which has grown past seven thousand
 * lines. Each area gets a scratch folder nobody else writes to.
 */
export async function runAreaChecks(dir: string): Promise<void> {
  for (const [name, run] of Object.entries(AREAS)) {
    const own = join(dir, `area-${name}`)
    mkdirSync(own, { recursive: true })
    await run(own)
  }
}

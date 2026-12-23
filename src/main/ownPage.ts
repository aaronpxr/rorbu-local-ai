import { fileURLToPath, pathToFileURL } from 'node:url'

/**
 * Whether `url` is the app's own page: the bundled index.html, or the dev
 * server while developing.
 *
 * The window's preload hands `window.rorbu` to whatever the window shows, so
 * "some file on this machine" is not a good enough answer. Only one page may
 * ever be loaded there, and only that page may call the main process.
 */
export function isOwnPage(
  url: string | undefined,
  own: { indexHtml: string; devUrl?: string },
  platform: NodeJS.Platform = process.platform
): boolean {
  if (!url) return false
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    return false
  }
  if (own.devUrl) return parsed.origin === new URL(own.devUrl).origin
  // A file URL with a host is a network share on Windows, never our bundle.
  if (parsed.protocol !== 'file:' || parsed.host) return false
  const same = (p: string): string => (platform === 'win32' ? p.toLowerCase() : p)
  try {
    return same(fileURLToPath(`file://${parsed.pathname}`)) === same(fileURLToPath(pathToFileURL(own.indexHtml)))
  } catch {
    return false
  }
}

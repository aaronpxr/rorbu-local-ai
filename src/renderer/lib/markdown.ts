import { marked, type Tokens } from 'marked'
import DOMPurify from 'dompurify'
import hljs from './highlight'
import { isSafeExternalHref, safeHref } from '@shared/links'
import { i18n } from '../i18n'

const ICONS: Record<string, string> = {
  ts: 'ph-file-ts',
  tsx: 'ph-file-tsx',
  js: 'ph-file-js',
  jsx: 'ph-file-jsx',
  py: 'ph-file-py',
  css: 'ph-file-css',
  html: 'ph-file-html',
  json: 'ph-brackets-curly',
  sh: 'ph-terminal-window',
  bash: 'ph-terminal-window',
  zsh: 'ph-terminal-window',
  sql: 'ph-database',
  md: 'ph-file-text',
  rs: 'ph-file-code',
  go: 'ph-file-code'
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
}

/** As `escapeHtml`, leaving entities the text already carries as they are. */
function escapeText(s: string): string {
  return s.replace(/&(?!#?\w+;)|[<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
}

/**
 * Languages worth guessing between. highlightAuto() otherwise scores the text
 * against every language in the common bundle, which is the bulk of the cost of
 * rendering a code block.
 */
const AUTO_SUBSET = [
  'typescript', 'javascript', 'python', 'bash', 'json', 'css', 'html',
  'rust', 'go', 'java', 'sql', 'yaml', 'markdown', 'xml'
]

const renderer = new marked.Renderer()

renderer.code = ({ text, lang }: Tokens.Code): string => {
  const language = (lang ?? '').trim().split(/\s+/)[0]
  let body: string
  try {
    body = language && hljs.getLanguage(language)
      ? hljs.highlight(text, { language, ignoreIllegals: true }).value
      : hljs.highlightAuto(text, AUTO_SUBSET).value
  } catch {
    body = escapeHtml(text)
  }
  const icon = ICONS[language] ?? 'ph-code'
  const label = language || i18n.t('markdown.code')
  const copy = escapeHtml(i18n.t('markdown.copy'))
  return `<div class="code-block"><div class="code-block__head"><i class="ph ${icon}"></i><span>${escapeHtml(
    label
  )}</span><button class="code-block__copy" data-copy type="button" title="${copy}" aria-label="${copy}"><i class="ph ph-copy" aria-hidden="true"></i></button></div><pre><code class="hljs">${body}</code></pre></div>`
}

renderer.link = ({ href, title, tokens }: Tokens.Link): string => {
  const text = renderer.parser.parseInline(tokens)
  const safe = safeHref(href)
  return `<a href="${escapeHtml(safe)}" title="${escapeHtml(title ?? '')}" data-external>${text}</a>`
}

/**
 * Tags models reach for inside Markdown — a line break in a table cell, a key
 * cap, a folded section. Written without attributes they are formatting and
 * nothing else, so they keep working.
 */
const PLAIN_TAG =
  /<(\/?)(br|hr|b|i|u|s|em|strong|small|mark|del|ins|sub|sup|kbd|code|p|ul|ol|li|details|summary)\s*\/?>/gi

/**
 * Raw HTML in an answer is shown as text, apart from the plain tags above.
 *
 * Passed through, it could carry a link of its own making, a class or an id of
 * the app's, or an attribute the click handler below acts on. An answer has no
 * business writing any of those into the window.
 */
renderer.html = ({ text }: Tokens.HTML | Tokens.Tag): string => {
  let out = ''
  let at = 0
  for (const m of text.matchAll(PLAIN_TAG)) {
    out += escapeText(text.slice(at, m.index)) + `<${m[1]}${m[2].toLowerCase()}>`
    at = m.index + m[0].length
  }
  return out + escapeText(text.slice(at))
}

/**
 * The CSP loads no picture from outside the app, so one in an answer was a
 * broken image. A link says what it is and leaves the choice to the reader.
 */
renderer.image = ({ href, title, text }: Tokens.Image): string => {
  const label = escapeHtml(text || title || href)
  if (/^data:image\/(png|jpe?g|gif|webp);base64,/i.test(href)) return `<img src="${escapeHtml(href)}" alt="${label}">`
  return `<a href="${escapeHtml(safeHref(href))}" title="${escapeHtml(title ?? '')}" data-external>${label}</a>`
}

marked.setOptions({ renderer, gfm: true, breaks: true })

export function renderMarkdown(text: string): string {
  const html = marked.parse(text ?? '', { async: false }) as string
  return DOMPurify.sanitize(html, {
    ADD_ATTR: ['data-copy', 'data-external', 'target'],
    FORBID_TAGS: ['style', 'iframe', 'object', 'embed', 'form', 'input'],
    FORBID_ATTR: ['onerror', 'onload', 'onclick', 'style']
  })
}

/** Wires the copy buttons and external links inside a rendered markdown block. */
export function bindMarkdownEvents(root: HTMLElement, openExternal: (url: string) => void): () => void {
  const onClick = (event: MouseEvent): void => {
    const target = event.target as HTMLElement
    const copy = target.closest('[data-copy]')
    if (copy) {
      const pre = copy.closest('.code-block')?.querySelector('code')
      if (pre?.textContent) {
        void navigator.clipboard.writeText(pre.textContent)
        const icon = copy.querySelector('i')
        if (icon) {
          icon.className = 'ph ph-check'
          setTimeout(() => {
            icon.className = 'ph ph-copy'
          }, 1200)
        }
      }
      return
    }
    // No link in an answer ever navigates the window; the ones the renderer
    // above made open in the browser.
    const link = target.closest('a') as HTMLAnchorElement | null
    if (link) {
      event.preventDefault()
      if (link.hasAttribute('data-external') && isSafeExternalHref(link.href)) openExternal(link.href)
    }
  }
  root.addEventListener('click', onClick)
  return () => root.removeEventListener('click', onClick)
}

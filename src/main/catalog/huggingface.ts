import { app } from 'electron'
import type { CatalogModel, Fit, HardwareSnapshot, QuantVariant, VariantPart } from '@shared/types'
import { QUANT_INFO, QUANT_ORDER } from '@shared/defaults'
import { settings } from '../store/settings'
import { estimateFit, estimateTokensPerSec } from '@core/models/fit'
import { CURATED, curatedByRepo, type CuratedEntry } from '@core/catalog/curated'
import { models } from '../models/registry'
import { groupPartsByQuant, partUrl, projectorPart, type HfTreeEntry } from '@core/catalog/parts'
import { isProjectorFile } from '@core/models/projector'
import { externalFetch } from '../net'
import { friendlyMessage } from '@core/errors'

const API = 'https://huggingface.co/api'

/**
 * Quantisations the shared tables do not list yet. MXFP4 is how gpt-oss is
 * published — its experts in 4-bit microscaling floats, the rest in 8 bits —
 * so it is the original, not a lossy copy of it.
 */
const EXTRA_QUANT_INFO: Record<string, { bpw: number; qualityDelta: number; label: string }> = {
  MXFP4: { bpw: 4.25, qualityDelta: 0, label: 'original' }
}

function quantInfo(quant: string): { bpw: number; qualityDelta: number; label: string } | undefined {
  return QUANT_INFO[quant] ?? EXTRA_QUANT_INFO[quant]
}

/** Where a quantisation sorts in the variant table; MXFP4 sits with the full-quality builds. */
function quantRank(quant: string): number {
  const at = QUANT_ORDER.indexOf(quant === 'MXFP4' ? 'Q8_0' : quant)
  return at === -1 ? 99 : at
}


function headers(): Record<string, string> {
  const token = settings.get().privacy.huggingFaceToken.trim()
  // The real version, not one typed in by hand that drifted at the next release.
  const h: Record<string, string> = { 'User-Agent': `Rorbu/${app.getVersion()}` }
  if (token) h.Authorization = `Bearer ${token}`
  return h
}

async function getJson<T>(url: string, timeoutMs = 12_000): Promise<T> {
  if (settings.get().privacy.offlineMode) throw new Error('Offline mode is on — switch it off in Settings → Privacy to browse Hugging Face.')
  let res: Response
  try {
    res = await externalFetch(url, { headers: headers(), signal: AbortSignal.timeout(timeoutMs) })
  } catch (err) {
    throw new Error(friendlyMessage(err, 'Hugging Face'), { cause: err })
  }
  if (!res.ok) throw new Error(hubRefusal(res.status, url.replace(API, '')))
  try {
    return (await res.json()) as T
  } catch (err) {
    throw new Error(friendlyMessage(err, 'Hugging Face'), { cause: err })
  }
}

/** What a refusal from the Hub means for the person looking at the catalogue. */
export function hubRefusal(status: number, what: string): string {
  if (status === 401 || status === 403) {
    return `Hugging Face refused access to ${what} (HTTP ${status}). Either no such model exists, or it is gated: then accept its licence on huggingface.co and add a token in Settings → Privacy.`
  }
  if (status === 404) return `Hugging Face has nothing at ${what} — the repository may have been renamed or removed.`
  if (status === 429) return 'Hugging Face is rate-limiting requests. Wait a minute, or add a token in Settings → Privacy.'
  if (status >= 500) return `Hugging Face had an internal error (HTTP ${status}). Try again later.`
  return `Hugging Face returned HTTP ${status} for ${what}.`
}

interface HfModel {
  id: string
  author?: string
  downloads?: number
  likes?: number
  gated?: boolean | string
  pipeline_tag?: string
  tags?: string[]
  cardData?: { license?: string }
  lastModified?: string
}

function capabilitiesFromTags(m: HfModel): CatalogModel['capabilities'] {
  const text = `${m.id} ${(m.tags ?? []).join(' ')}`.toLowerCase()
  const caps: CatalogModel['capabilities'] = []
  if (/embed|sentence-similarity|feature-extraction/.test(text)) return ['embedding']
  caps.push('chat')
  if (/coder|code/.test(text)) caps.push('code')
  if (/vision|image-text|multimodal|vl\b/.test(text)) caps.push('vision')
  if (/reason|r1|qwq|think/.test(text)) caps.push('reasoning')
  caps.push('tools')
  return caps
}

function paramsFromId(id: string): { label: string; count: number } {
  const m = /(\d+(?:\.\d+)?)\s*[bB](?![a-z])/.exec(id)
  if (m) return { label: `${m[1]}B`, count: Number(m[1]) * 1e9 }
  const mm = /(\d+(?:\.\d+)?)\s*[mM](?![a-z])/.exec(id)
  if (mm) return { label: `${mm[1]}M`, count: Number(mm[1]) * 1e6 }
  return { label: '—', count: 7e9 }
}

/**
 * The context a catalogue model would run with once loaded: the one set in
 * Settings, capped by what the model supports — what `engine.load` passes to
 * the runtime. The catalogue used to rate every model at 8k whatever the
 * setting, so with 32k set a model rated "Fits" did not, because its KV cache
 * was four times what the estimate had counted. Without a known maximum the
 * setting alone counts, as it does at load.
 */
export function catalogContext(modelContext?: number): number {
  const set = settings.get().inference.contextLength || 8192
  return modelContext ? Math.min(set, modelContext) : set
}

function installedRepos(): Set<string> {
  return new Set(models.list().map((m) => m.repo.toLowerCase()))
}

function toCatalog(m: HfModel, hw: HardwareSnapshot): CatalogModel {
  const curated = curatedByRepo(m.id)
  const p = paramsFromId(m.id)
  const parameterCount = curated?.parameterCount ?? p.count
  const defaultSizeBytes = curated?.defaultSizeBytes ?? Math.round((parameterCount * 4.83) / 8)
  const contextLength = curated?.contextLength ?? 32768
  return {
    id: m.id,
    name: curated?.name ?? m.id.split('/').pop()!.replace(/-GGUF$/i, '').replace(/[._]/g, ' '),
    repo: m.id,
    publisher: curated?.publisher ?? m.author ?? m.id.split('/')[0],
    // A key and its numbers; the renderer words it (models:blurb). The count
    // used to be formatted here, in whatever locale the main process had.
    blurb: curated ? { key: 'curated', id: curated.id } : { key: 'gguf', params: p.label, downloads: m.downloads },
    params: curated?.params ?? p.label,
    contextLength,
    capabilities: curated?.capabilities ?? capabilitiesFromTags(m),
    downloads: m.downloads,
    likes: m.likes,
    defaultSizeBytes,
    gated: Boolean(m.gated),
    license: curated?.license ?? m.cardData?.license,
    installed: installedRepos().has(m.id.toLowerCase()),
    fit: estimateFit(
      { weightsBytes: defaultSizeBytes, contextLength: catalogContext(curated?.contextLength), parameterCount },
      hw
    )
  }
}

function curatedToCatalog(c: CuratedEntry, hw: HardwareSnapshot): CatalogModel {
  return {
    id: c.repo,
    name: c.name,
    repo: c.repo,
    publisher: c.publisher,
    blurb: { key: 'curated', id: c.id },
    params: c.params,
    contextLength: c.contextLength,
    capabilities: c.capabilities,
    defaultSizeBytes: c.defaultSizeBytes,
    license: c.license,
    installed: installedRepos().has(c.repo.toLowerCase()),
    fit: estimateFit(
      {
        weightsBytes: c.defaultSizeBytes,
        contextLength: catalogContext(c.contextLength),
        parameterCount: c.parameterCount
      },
      hw
    )
  }
}

export async function searchModels(query: string, hw: HardwareSnapshot, limit = 24): Promise<CatalogModel[]> {
  const q = query.trim()
  if (!q) return recommended(hw)
  if (settings.get().privacy.offlineMode) {
    const needle = q.toLowerCase()
    return CURATED.filter((c) => `${c.name} ${c.repo} ${c.blurb}`.toLowerCase().includes(needle)).map((c) =>
      curatedToCatalog(c, hw)
    )
  }
  const url = `${API}/models?search=${encodeURIComponent(q)}&filter=gguf&sort=downloads&direction=-1&limit=${limit}&full=false`
  const list = await getJson<HfModel[]>(url)
  return list.map((m) => toCatalog(m, hw))
}

export async function trending(hw: HardwareSnapshot, limit = 12): Promise<CatalogModel[]> {
  if (settings.get().privacy.offlineMode) {
    return CURATED.filter((c) => c.tags.includes('trending')).map((c) => curatedToCatalog(c, hw))
  }
  try {
    const url = `${API}/models?filter=gguf&sort=downloads&direction=-1&limit=${limit}&full=false`
    const list = await getJson<HfModel[]>(url)
    return list.map((m) => toCatalog(m, hw))
  } catch {
    return CURATED.filter((c) => c.tags.includes('trending')).map((c) => curatedToCatalog(c, hw))
  }
}

/** The "recommended for your machine" rail: curated entries ranked by how well they fit. */
export function recommended(hw: HardwareSnapshot): CatalogModel[] {
  const rank: Record<string, number> = { fits: 0, tight: 1, 'wont-fit': 2 }
  return CURATED.filter((c) => c.tags.includes('recommended') || c.tags.includes('coder'))
    .map((c) => curatedToCatalog(c, hw))
    .sort((a, b) => {
      const d = rank[a.fit!.verdict] - rank[b.fit!.verdict]
      if (d !== 0) return d
      return b.defaultSizeBytes - a.defaultSizeBytes
    })
    .slice(0, 6)
}

/** Every GGUF quantisation published in a repo, sized and rated for this machine. */
export async function variantsFor(repo: string, hw: HardwareSnapshot): Promise<QuantVariant[]> {
  const curated = curatedByRepo(repo)
  const contextLength = catalogContext(curated?.contextLength)

  let files: HfTreeEntry[]
  try {
    files = await getJson<HfTreeEntry[]>(`${API}/models/${repo}/tree/main?recursive=true`)
  } catch (err) {
    if (!curated) throw err
    // Offline or gated: synthesise the table from parameter count.
    return QUANT_ORDER.filter((q) => QUANT_INFO[q])
      .map((q) => {
        const info = QUANT_INFO[q]
        const path = `${repo.split('/').pop()}-${q}.gguf`
        const sizeBytes = Math.round((curated.parameterCount * info.bpw) / 8)
        return buildVariant(repo, [{ path, sizeBytes, url: partUrl(repo, path) }], q, contextLength, hw, curated)
      })
      .filter((v) => v.sizeBytes > 0)
  }

  // A vision repo's projector goes with every variant: without it the weights
  // load and every image is refused. Its size counts towards the download and
  // towards what has to fit in memory, because it does both.
  const projector = projectorPart(repo, files)
  const out = [...groupPartsByQuant(repo, files).entries()]
    .map(([quant, parts]) => buildVariant(repo, projector ? [...parts, projector] : parts, quant, contextLength, hw, curated))
    .sort((a, b) => quantRank(a.quant) - quantRank(b.quant))

  // Mark the largest variant that still fits comfortably as the recommendation.
  const best = out.find((v) => v.fit.verdict === 'fits') ?? out.find((v) => v.fit.verdict === 'tight')
  if (best) best.recommended = true
  return out
}

function buildVariant(
  repo: string,
  parts: VariantPart[],
  quant: string,
  contextLength: number,
  hw: HardwareSnapshot,
  curated?: CuratedEntry
): QuantVariant {
  const info = quantInfo(quant) ?? { bpw: 4.8, qualityDelta: -2, label: 'unknown' }
  const sizeBytes = parts.reduce((n, p) => n + p.sizeBytes, 0)
  const path = parts[0]?.path ?? ''
  const fit: Fit = estimateFit(
    { weightsBytes: sizeBytes, contextLength, parameterCount: curated?.parameterCount },
    hw
  )
  // MoE decode speed tracks active parameters, not total weights; and the
  // projector only runs when there is an image, so it is not read per token.
  const speedBytes = curated?.activeParameterCount
    ? Math.round((curated.activeParameterCount * info.bpw) / 8)
    : parts.filter((p) => !isProjectorFile(p.path)).reduce((n, p) => n + p.sizeBytes, 0)
  return {
    quant,
    filename: path,
    sizeBytes,
    parts,
    vramBytes: fit.requiredBytes,
    estTokensPerSec: estimateTokensPerSec(speedBytes, hw, fit),
    qualityDelta: info.qualityDelta,
    recommended: false,
    url: parts[0]?.url ?? partUrl(repo, path),
    fit
  }
}

export async function resolveDefaultVariant(
  repo: string,
  hw: HardwareSnapshot,
  preferredQuant?: string
): Promise<QuantVariant | null> {
  const variants = await variantsFor(repo, hw)
  if (!variants.length) return null
  const want = preferredQuant ?? settings.get().storage.defaultQuant
  return (
    variants.find((v) => v.quant === want) ??
    variants.find((v) => v.recommended) ??
    variants.find((v) => v.fit.verdict === 'fits') ??
    variants[0]
  )
}

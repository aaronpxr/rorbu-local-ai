import type { Capability } from '../shared/types'

export interface CuratedEntry {
  id: string
  name: string
  repo: string
  publisher: string
  /**
   * In English, for the offline search to match against. What the catalogue
   * shows is `models:blurb.<id>` in the language on screen; the self-test
   * keeps the English one there the same as this.
   */
  blurb: string
  params: string
  /** Parameter count used for per-quant size maths when the repo listing is unavailable. */
  parameterCount: number
  /** Active parameters for mixture-of-experts models — what actually sets the speed. */
  activeParameterCount?: number
  contextLength: number
  capabilities: Capability[]
  license: string
  /** Rough default download size for the recommended quant, in bytes. */
  defaultSizeBytes: number
  tags: ('recommended' | 'trending' | 'coder' | 'tiny' | 'vision' | 'embedding' | 'reasoning')[]
}

const B = 1024 ** 3

/**
 * A seed list so the Models tab is useful on first run and offline. Anything
 * here is still resolved against the live Hugging Face listing before download.
 */
export const CURATED: CuratedEntry[] = [
  {
    id: 'qwen3-14b',
    name: 'Qwen3 14B Instruct',
    repo: 'Qwen/Qwen3-14B-GGUF',
    publisher: 'Qwen',
    blurb: 'Best all-rounder at this size. Strong reasoning, 128k context.',
    params: '14B',
    parameterCount: 14.8e9,
    contextLength: 131072,
    capabilities: ['chat', 'code', 'tools', 'reasoning'],
    license: 'apache-2.0',
    defaultSizeBytes: 9.1 * B,
    tags: ['recommended']
  },
  {
    id: 'qwen3-coder-30b',
    name: 'Qwen3-Coder 30B A3B',
    repo: 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF',
    publisher: 'Qwen',
    blurb: 'MoE — runs like a 3B while thinking like a 30B. The code agent’s default.',
    params: '30B',
    parameterCount: 30.5e9,
    activeParameterCount: 3.3e9,
    contextLength: 262144,
    capabilities: ['chat', 'code', 'tools'],
    license: 'apache-2.0',
    defaultSizeBytes: 17.4 * B,
    tags: ['recommended', 'coder']
  },
  {
    id: 'llama-3.3-70b',
    name: 'Llama 3.3 70B Instruct',
    repo: 'unsloth/Llama-3.3-70B-Instruct-GGUF',
    publisher: 'Meta',
    blurb: 'Frontier-class writing quality, but heavy — plan for 48 GB.',
    params: '70B',
    parameterCount: 70.6e9,
    contextLength: 131072,
    capabilities: ['chat', 'tools'],
    license: 'llama3.3',
    defaultSizeBytes: 42.5 * B,
    tags: ['recommended']
  },
  {
    id: 'llama-3.2-3b',
    name: 'Llama 3.2 3B Instruct',
    repo: 'bartowski/Llama-3.2-3B-Instruct-GGUF',
    publisher: 'Meta',
    blurb: 'Tiny and instant. Good for quick questions and autocomplete.',
    params: '3B',
    parameterCount: 3.2e9,
    contextLength: 131072,
    capabilities: ['chat', 'tools'],
    license: 'llama3.2',
    defaultSizeBytes: 2.0 * B,
    tags: ['recommended', 'tiny']
  },
  {
    id: 'qwen3-8b',
    name: 'Qwen3 8B',
    repo: 'Qwen/Qwen3-8B-GGUF',
    publisher: 'Qwen',
    blurb: 'The smallest Qwen3 that still writes a decent page. Good ceiling for a 16 GB machine.',
    params: '8B',
    parameterCount: 8.2e9,
    contextLength: 32768,
    capabilities: ['chat', 'code', 'tools', 'reasoning'],
    license: 'apache-2.0',
    defaultSizeBytes: 5.0 * B,
    tags: ['recommended']
  },
  {
    id: 'qwen3-4b',
    name: 'Qwen3 4B',
    repo: 'Qwen/Qwen3-4B-GGUF',
    publisher: 'Qwen',
    blurb: 'The sweet spot on 8 GB. Handles chat and small edits well; design output is plain but usable.',
    params: '4B',
    parameterCount: 4.0e9,
    contextLength: 32768,
    capabilities: ['chat', 'code', 'tools', 'reasoning'],
    license: 'apache-2.0',
    defaultSizeBytes: 2.5 * B,
    tags: ['recommended', 'tiny']
  },
  {
    id: 'gemma-3-4b',
    name: 'Gemma 3 4B IT',
    repo: 'unsloth/gemma-3-4b-it-GGUF',
    publisher: 'Google',
    blurb: 'Small enough for 8 GB and it can see — the only way to use design reference images on a light machine.',
    params: '4B',
    parameterCount: 4.3e9,
    contextLength: 131072,
    capabilities: ['chat', 'vision', 'tools'],
    license: 'gemma',
    defaultSizeBytes: 2.6 * B,
    tags: ['recommended', 'tiny', 'vision']
  },
  {
    id: 'qwen2.5-coder-3b',
    name: 'Qwen2.5-Coder 3B',
    repo: 'bartowski/Qwen2.5-Coder-3B-Instruct-GGUF',
    publisher: 'Qwen',
    blurb: 'Quick, focused edits on a light machine. Not a planner — give it one file at a time.',
    params: '3B',
    parameterCount: 3.1e9,
    contextLength: 32768,
    capabilities: ['chat', 'code', 'tools'],
    license: 'qwen-research',
    defaultSizeBytes: 1.9 * B,
    tags: ['coder', 'tiny']
  },
  {
    id: 'phi-4-mini',
    name: 'Phi-4-mini 3.8B',
    repo: 'bartowski/microsoft_Phi-4-mini-instruct-GGUF',
    publisher: 'Microsoft',
    blurb: 'Dense and maths-leaning for its size. Follows instructions unusually tightly.',
    params: '3.8B',
    parameterCount: 3.8e9,
    contextLength: 131072,
    capabilities: ['chat', 'code', 'reasoning'],
    license: 'mit',
    defaultSizeBytes: 2.3 * B,
    tags: ['tiny']
  },
  {
    id: 'qwen3-1.7b',
    name: 'Qwen3 1.7B',
    repo: 'Qwen/Qwen3-1.7B-GGUF',
    publisher: 'Qwen',
    blurb: 'Runs anywhere, answers instantly. Fine for quick questions, out of its depth on real work.',
    params: '1.7B',
    parameterCount: 1.7e9,
    contextLength: 32768,
    capabilities: ['chat', 'tools'],
    license: 'apache-2.0',
    defaultSizeBytes: 1.1 * B,
    tags: ['tiny']
  },
  {
    id: 'mistral-small-3.2',
    name: 'Mistral Small 3.2 24B',
    repo: 'bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF',
    publisher: 'Mistral AI',
    blurb: 'Fast European alternative, Apache 2.0.',
    params: '24B',
    parameterCount: 23.6e9,
    contextLength: 131072,
    capabilities: ['chat', 'code', 'tools', 'vision'],
    license: 'apache-2.0',
    defaultSizeBytes: 14.3 * B,
    tags: ['trending']
  },
  {
    id: 'gemma-3-12b',
    name: 'Gemma 3 12B IT',
    repo: 'unsloth/gemma-3-12b-it-GGUF',
    publisher: 'Google',
    blurb: 'Vision input, good at summarising.',
    params: '12B',
    parameterCount: 12.2e9,
    contextLength: 131072,
    capabilities: ['chat', 'vision', 'tools'],
    license: 'gemma',
    defaultSizeBytes: 7.8 * B,
    tags: ['trending', 'vision']
  },
  {
    id: 'nomic-embed-v2',
    name: 'nomic-embed-text v2',
    repo: 'nomic-ai/nomic-embed-text-v2-moe-GGUF',
    publisher: 'Nomic AI',
    blurb: 'Embeddings for file search.',
    params: '475M',
    parameterCount: 475e6,
    contextLength: 8192,
    capabilities: ['embedding'],
    license: 'apache-2.0',
    defaultSizeBytes: 0.3 * B,
    tags: ['trending', 'embedding']
  },
  {
    id: 'deepseek-r1-32b',
    name: 'DeepSeek-R1-Distill 32B',
    repo: 'bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF',
    publisher: 'DeepSeek',
    blurb: 'Shows its work. Slow, but the best local reasoning at 24 GB.',
    params: '32B',
    parameterCount: 32.8e9,
    contextLength: 131072,
    capabilities: ['chat', 'code', 'reasoning'],
    license: 'mit',
    defaultSizeBytes: 19.9 * B,
    tags: ['trending', 'reasoning']
  },
  {
    id: 'qwen2.5-coder-7b',
    name: 'Qwen2.5-Coder 7B Instruct',
    repo: 'bartowski/Qwen2.5-Coder-7B-Instruct-GGUF',
    publisher: 'Qwen',
    blurb: 'Small, quick and surprisingly good at edits.',
    params: '7B',
    parameterCount: 7.6e9,
    contextLength: 32768,
    capabilities: ['chat', 'code', 'tools'],
    license: 'apache-2.0',
    defaultSizeBytes: 4.7 * B,
    tags: ['coder']
  },
  {
    id: 'phi-4',
    name: 'Phi-4 14B',
    repo: 'bartowski/phi-4-GGUF',
    publisher: 'Microsoft',
    blurb: 'Dense, maths-heavy, punches above its size.',
    params: '14B',
    parameterCount: 14.7e9,
    contextLength: 16384,
    capabilities: ['chat', 'code', 'reasoning'],
    license: 'mit',
    defaultSizeBytes: 9.1 * B,
    tags: ['trending']
  }
]

export function curatedByTag(tag: CuratedEntry['tags'][number]): CuratedEntry[] {
  return CURATED.filter((m) => m.tags.includes(tag))
}

export function curatedByRepo(repo: string): CuratedEntry | undefined {
  return CURATED.find((m) => m.repo.toLowerCase() === repo.toLowerCase())
}

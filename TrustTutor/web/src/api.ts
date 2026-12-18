// Typed calls to the FastAPI backend. Every request goes to /api/...;
// in development Vite forwards these to http://localhost:8000.

export type Mode = 'llm_only' | 'basic' | 'trusttutor'
export type DocType = 'syllabus' | 'notes' | 'textbook' | 'past_paper'

export interface Health {
  status: string
  llm_provider: string
  llm_model: string
  keys: { gemini: boolean; groq: boolean }
  embed_model: string
  rerank_model: string
  verify_model: string
  device: string
  refuse_threshold: number
}

export interface Collection {
  id: number
  name: string
  description: string
  created_at: string
  document_count: number
  chunk_count: number
  indexing: number // files still queued or being read; the index is rebuilt after the last one
}

export interface Doc {
  id: number
  collection_id: number
  filename: string
  doc_type: DocType
  year: number | null
  pages: number
  ocr_pages: number
  chunk_count: number
  status: 'processing' | 'ready' | 'failed'
  error: string | null
  created_at: string
  duplicate?: boolean
}

export interface Evidence {
  tag: string
  chunk_id: number
  document_id: number
  filename: string
  page_start: number
  page_end: number
  heading_path: string
  text?: string
  vector_score: number | null
  vector_rank: number | null
  bm25_score: number | null
  bm25_rank: number | null
  rrf_score: number | null
  rerank_score: number | null
  cited: boolean
}

export interface Claim {
  text: string
  tags: string[]
  status: 'supported' | 'unsupported' | 'no_citation' | 'skipped'
  score: number | null
  best_source: string | null
}

export interface Verification {
  claims: Claim[]
  checked: number
  supported: number
  ratio: number
  threshold: number
  min_supported: number
  policy?: 'trim' | 'refuse'
}

export interface Answer {
  question: string
  mode: Mode
  marks: number | null
  verdict: 'answered' | 'refused' | 'error'
  refusal_gate: string | null
  refusal_reason: string | null
  answer: string
  citations: Evidence[]
  evidence: Evidence[]
  top_score: number | null
  score_kind: 'rerank' | 'vector' | null
  threshold: number | null
  verification: Verification | null
  draft_answer: string | null
  search_query?: string | null // when the question was searched in spelled-out form ("DSA" -> "Data Structures and Algorithms")
  removed_claims?: string[] // trim policy: sentences dropped because the book does not back them
  provider: string | null
  model: string | null
  cached: boolean
  latency_ms: number
  timings: { retrieve_ms?: number; generate_ms?: number; verify_ms?: number }
}

export interface HistoryItem {
  id: number
  question: string
  mode: Mode
  marks: number | null
  answer: string
  verdict: Answer['verdict']
  refusal_gate: string | null
  citations: Evidence[]
  latency_ms: number
  created_at: string
}

export class ApiError extends Error {
  status: number
  code?: string
  constructor(status: number, message: string, code?: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    let code: string | undefined
    try {
      const body = await res.json()
      const d = body?.detail
      if (typeof d === 'string') msg = d
      else if (d?.message) ({ message: msg, code } = d)
      else if (d) msg = JSON.stringify(d)
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg, code)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  health: () => request<Health>('/api/health'),
  collections: () => request<Collection[]>('/api/collections'),
  createCollection: (name: string, description = '') =>
    request<Collection>('/api/collections', json({ name, description })),
  deleteCollection: (id: number) => request<void>(`/api/collections/${id}`, { method: 'DELETE' }),
  documents: (cid: number) => request<Doc[]>(`/api/collections/${cid}/documents`),
  upload: (cid: number, file: File, docType: DocType, year?: number) => {
    const form = new FormData()
    form.append('file', file)
    form.append('doc_type', docType)
    if (year) form.append('year', String(year))
    return request<Doc>(`/api/collections/${cid}/documents`, { method: 'POST', body: form })
  },
  /** Upload with a progress callback (fetch cannot report upload progress). */
  uploadWithProgress: (cid: number, file: File, docType: DocType, year: number | undefined, onProgress: (pct: number) => void) =>
    new Promise<Doc>((resolve, reject) => {
      const form = new FormData()
      form.append('file', file)
      form.append('doc_type', docType)
      if (year) form.append('year', String(year))
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `/api/collections/${cid}/documents`)
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100))
      xhr.onload = () => {
        let body: { detail?: unknown } & Partial<Doc> = {}
        try {
          body = JSON.parse(xhr.responseText)
        } catch {
          /* not JSON */
        }
        if (xhr.status >= 200 && xhr.status < 300) resolve(body as Doc)
        else reject(new Error(typeof body.detail === 'string' ? body.detail : `${xhr.status} ${xhr.statusText}`))
      }
      xhr.onerror = () => reject(new Error('Network error: is the backend running?'))
      xhr.send(form)
    }),
  deleteDocument: (id: number) => request<void>(`/api/documents/${id}`, { method: 'DELETE' }),
  ask: (body: { collection_id: number | null; question: string; mode: Mode; marks: number | null }) =>
    request<Answer>('/api/ask', json(body)),
  history: (cid: number) => request<HistoryItem[]>(`/api/collections/${cid}/history`),
  fileUrl: (docId: number, page?: number) => `/api/documents/${docId}/file${page ? `#page=${page}` : ''}`,
}

// --- Learn mode -------------------------------------------------------------------

export interface Mastery {
  score: number
  total: number
  attempts: number
  ratio: number
  weak: boolean
}

export interface Topic {
  key: string
  title: string
  pages: [number, number]
  chunk_ids: number[]
  mastery: Mastery | null
}

export interface Unit {
  key: string
  title: string
  document_id: number
  filename: string
  source: 'outline' | 'headings'
  mastery: Mastery | null
  topics: Topic[]
}

export interface Concept {
  name: string
  summary: string
  covered?: boolean
}

export interface Lesson extends Omit<Answer, 'question' | 'mode' | 'marks' | 'top_score' | 'score_kind' | 'threshold' | 'timings'> {
  topic_key: string
  chapter: string
  title: string
  pages: [number, number]
  concepts: Concept[]
  coverage?: { chunks_read: number; chunks_total: number; last_page_read: number | null; complete: boolean }
}

export interface FinalStatus {
  unlocked: boolean
  done: number
  total: number
  remaining: string[]
  last: { score: number; total: number; ratio: number; attempts: number } | null
}

export interface SavedLearn {
  lesson: Lesson | null
  quiz: Quiz | null
  result: QuizResult | null
  last: 'lesson' | 'quiz' | 'result' | null
}

export interface QuizQuestion {
  index: number
  type: 'mcq' | 'short'
  concept: string
  question: string
  options?: string[]
}

export interface Quiz {
  quiz_id: number
  topic_key: string
  title: string
  chapter: string
  dropped_unverified: number
  concepts: string[]
  questions: QuizQuestion[]
}

export interface SourceRef {
  chunk_id: number
  document_id: number
  filename: string
  page_start: number
  page_end: number
}

export interface QuizResult {
  quiz_id: number
  topic_key: string
  title: string
  score: number
  total: number
  ratio: number
  missed_concepts: string[]
  results: {
    index: number
    type: 'mcq' | 'short'
    concept: string
    question: string
    given: number | string | null
    mark: 'CORRECT' | 'PARTIAL' | 'WRONG'
    correct_answer: string
    correct_index?: number
    options?: string[]
    explanation: string
    feedback: string
    fact: string
    source: SourceRef
  }[]
}

export const learnApi = {
  topics: (cid: number) => request<Unit[]>(`/api/collections/${cid}/topics`),
  prerequisites: (cid: number) => request<Record<string, string[]>>(`/api/collections/${cid}/prerequisites`),
  teach: (cid: number, topicKey: string, revise = false, focus?: string[]) =>
    request<Lesson>('/api/learn/teach', json({ collection_id: cid, topic_key: topicKey, revise, focus })),
  quiz: (cid: number, topicKey: string) => request<Quiz>('/api/learn/quiz', json({ collection_id: cid, topic_key: topicKey })),
  finalStatus: (cid: number) => request<FinalStatus>(`/api/collections/${cid}/final`),
  final: (cid: number) => request<Quiz>('/api/learn/final', json({ collection_id: cid })),
  saved: (cid: number, topicKey: string) =>
    request<SavedLearn>(`/api/learn/saved?collection_id=${cid}&topic_key=${encodeURIComponent(topicKey)}`),
  submit: (quizId: number, answers: (number | string | null)[]) =>
    request<QuizResult>(`/api/learn/quiz/${quizId}/submit`, json({ answers })),
}

export const MODE_LABELS: Record<Mode, string> = {
  trusttutor: 'TrustTutor (hybrid + re-rank + claim check + refusal)',
  basic: 'Basic RAG (vector search only)',
  llm_only: 'LLM only (no material)',
}

export const GATE_LABELS: Record<string, string> = {
  low_retrieval_score: 'Gate 1 · retrieval score too low',
  llm_not_found: 'Gate 2 · model found no answer in the sources',
  no_citations: 'Gate 2 · answer had no citations',
  claims_unsupported: 'Gate 3 · too many claims not backed by their sources',
}

export const pages = (e: { page_start: number; page_end: number }) =>
  e.page_start === e.page_end ? `p. ${e.page_start}` : `pp. ${e.page_start}–${e.page_end}`

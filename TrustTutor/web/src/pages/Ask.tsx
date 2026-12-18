import { useEffect, useState } from 'react'
import { api, GATE_LABELS, MODE_LABELS, pages, type Answer, type Collection, type Mode } from '../api'
import AnswerText from '../components/AnswerText'
import ClaimCheck from '../components/ClaimCheck'
import CopyButton from '../components/CopyButton'
import EvidencePanel from '../components/EvidencePanel'
import ErrorCard from '../components/ErrorCard'
import AutoTextarea from '../components/AutoTextarea'

// Ask: question in, cited answer (or a refusal) out, with the evidence beside it.

/** Answer as plain text for the clipboard: [S1] becomes (file, p. N) and a source list is added. */
function plainAnswer(a: Answer): string {
  const byTag = new Map(a.evidence.map((e) => [e.tag, e]))
  const text = a.answer
    .replace(/\*\*/g, '')
    .replace(/\[S(\d+)(?:\s*,\s*S?(\d+))*\]/g, (m) => {
      const refs = [...m.matchAll(/\d+/g)].map((n) => byTag.get(`S${n[0]}`)).filter(Boolean)
      return refs.length ? `(${refs.map((e) => `${e!.filename}, ${pages(e!)}`).join('; ')})` : m
    })
  return `Q: ${a.question}\n\n${text}`
}

const MARKS: { value: number | null; label: string }[] = [
  { value: null, label: 'Concise' },
  { value: 2, label: '2 marks' },
  { value: 5, label: '5 marks' },
  { value: 10, label: '10 marks' },
]

// The last question and answer per knowledge base are kept in the browser, so they survive
// switching tabs and reloading. A question still being answered keeps running when you
// leave the tab; its answer is waiting when you come back.
type Saved = { question: string; mode: Mode; marks: number | null; answer: Answer | null }
const storeKey = (cid: number | null) => `ask.last.${cid ?? 'none'}`
const inflight = new Map<string, Promise<Answer>>()

function loadSaved(cid: number | null): Saved {
  try {
    const raw = localStorage.getItem(storeKey(cid))
    if (raw) return JSON.parse(raw) as Saved
  } catch {
    /* ignore a broken entry */
  }
  return { question: '', mode: 'trusttutor', marks: null, answer: null }
}

function save(cid: number | null, s: Saved) {
  try {
    localStorage.setItem(storeKey(cid), JSON.stringify(s))
  } catch {
    /* storage full: keep working without it */
  }
}

export default function Ask({ collection }: { collection: Collection | null }) {
  const cid = collection?.id ?? null
  const [initial] = useState(() => loadSaved(cid))
  const [question, setQuestion] = useState(initial.question)
  const [mode, setMode] = useState<Mode>(initial.mode)
  const [marks, setMarks] = useState<number | null>(initial.marks)
  const [answer, setAnswer] = useState<Answer | null>(initial.answer)
  const [loading, setLoading] = useState(() => inflight.has(storeKey(cid)))
  const [error, setError] = useState<unknown>(null)
  const [active, setActive] = useState<string | null>(null)

  // keep the typed question and settings too, not only the answer
  useEffect(() => {
    save(cid, { ...loadSaved(cid), question, mode, marks })
  }, [cid, question, mode, marks])

  const follow = async (p: Promise<Answer>) => {
    setLoading(true)
    setError(null)
    setActive(null)
    try {
      setAnswer(await p)
    } catch (e) {
      setError(e)
    } finally {
      setLoading(false)
    }
  }

  // a question asked before you left the tab: pick up its answer
  useEffect(() => {
    const p = inflight.get(storeKey(cid))
    if (p) follow(p)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const submit = async () => {
    if (!question.trim()) return
    if (mode !== 'llm_only' && !collection) return setError('Pick a knowledge base first (top right).')
    const key = storeKey(cid)
    const p = api.ask({ collection_id: cid, question, mode, marks }).then((a) => {
      save(cid, { ...loadSaved(cid), answer: a })
      return a
    })
    inflight.set(key, p)
    p.finally(() => inflight.delete(key)).catch(() => {})
    await follow(p)
  }

  const cite = (tag: string) => {
    setActive(tag)
    document.getElementById(`ev-${tag}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_420px]">
      <div className="space-y-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <AutoTextarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) submit()
            }}
            rows={3}
            placeholder={collection ? `Ask about ${collection.name}…` : 'Pick a knowledge base first (top right)'}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 focus:border-indigo-500 focus:outline-none"
          />
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <select value={mode} onChange={(e) => setMode(e.target.value as Mode)} className="rounded-lg border border-slate-300 px-2 py-2 text-sm">
              {(Object.keys(MODE_LABELS) as Mode[]).map((m) => (
                <option key={m} value={m}>
                  {MODE_LABELS[m]}
                </option>
              ))}
            </select>
            <div className="flex overflow-hidden rounded-lg border border-slate-300 text-sm">
              {MARKS.map((m) => (
                <button
                  key={m.label}
                  onClick={() => setMarks(m.value)}
                  className={`px-3 py-2 ${marks === m.value ? 'bg-indigo-600 text-white' : 'bg-white hover:bg-slate-50'}`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <button
              onClick={submit}
              disabled={loading}
              className="ml-auto rounded-lg bg-indigo-600 px-5 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:bg-slate-400"
            >
              {loading ? 'Thinking…' : 'Ask'}
            </button>
          </div>
          <p className="mt-2 text-xs text-slate-400">Ctrl + Enter to ask</p>
        </div>

        {error ? <ErrorCard error={error} onRetry={submit} /> : null}

        {answer && (
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
              {answer.verdict === 'answered' && <span className="rounded-full bg-emerald-100 px-2 py-0.5 font-medium text-emerald-800">Answered from your material</span>}
              {answer.verdict === 'refused' && <span className="rounded-full bg-amber-100 px-2 py-0.5 font-medium text-amber-800">Refused</span>}
              {answer.verdict === 'error' && <span className="rounded-full bg-rose-100 px-2 py-0.5 font-medium text-rose-800">Error</span>}
              <span className="text-slate-500">{MODE_LABELS[answer.mode]}</span>
              {answer.provider && (
                <span className="text-slate-400">
                  · {answer.provider} / {answer.model}
                </span>
              )}
              {answer.search_query && (
                <span className="w-full text-xs text-slate-500" title="Short forms are spelled out before searching your material">
                  Searched your material for: <span className="selectable italic">{answer.search_query}</span>
                </span>
              )}
              <span className="text-slate-400">· {(answer.latency_ms / 1000).toFixed(1)} s</span>
              {answer.verdict === 'answered' && <CopyButton text={plainAnswer(answer)} />}
            </div>

            {answer.verdict === 'refused' ? (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
                <p className="font-semibold text-amber-900">{answer.answer}</p>
                <p className="selectable mt-1 text-sm text-amber-800">{answer.refusal_reason}</p>
                {answer.refusal_gate && <p className="mt-2 text-xs text-amber-700">{GATE_LABELS[answer.refusal_gate] ?? answer.refusal_gate}</p>}
                {answer.draft_answer && (
                  <details className="mt-3 text-sm">
                    <summary className="cursor-pointer text-xs font-medium text-amber-800">Show the rejected draft answer</summary>
                    <div className="mt-2 rounded border border-amber-200 bg-white p-3 opacity-80">
                      <AnswerText text={answer.draft_answer} evidence={answer.evidence} onCite={cite} />
                    </div>
                  </details>
                )}
                {answer.verification && <ClaimCheck v={answer.verification} onCite={cite} open />}
                {answer.evidence.length > 0 && !answer.draft_answer && (
                  <p className="mt-2 text-xs text-amber-700">
                    Closest sections: {[...new Set(answer.evidence.slice(0, 3).map((e) => e.heading_path || e.filename))].join(' · ')}
                  </p>
                )}
              </div>
            ) : answer.verdict === 'error' ? (
              <ErrorCard error={new Error(answer.refusal_reason ?? 'The answer could not be written.')} onRetry={submit} />
            ) : (
              <>
                <AnswerText text={answer.answer} evidence={answer.evidence} onCite={cite} />
                {answer.removed_claims && answer.removed_claims.length > 0 && (
                  <p className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
                    {answer.removed_claims.length} sentence{answer.removed_claims.length > 1 ? 's were' : ' was'} removed from this answer because
                    the cited pages do not back {answer.removed_claims.length > 1 ? 'them' : 'it'}. See the claim check below.
                  </p>
                )}
                {answer.verification && <ClaimCheck v={answer.verification} onCite={cite} trimmed={!!answer.removed_claims?.length} />}
                {answer.mode === 'llm_only' && (
                  <p className="mt-3 rounded-lg bg-slate-100 px-3 py-2 text-xs text-slate-600">
                    LLM-only mode: this answer is not checked against your material and has no sources.
                  </p>
                )}
              </>
            )}
          </div>
        )}
      </div>

      <aside className="space-y-3">
        <h2 className="text-sm font-semibold tracking-wide text-slate-500 uppercase">Evidence</h2>
        {answer ? <EvidencePanel answer={answer} active={active} /> : <p className="text-sm text-slate-500">Sources used for the answer appear here.</p>}
      </aside>
    </div>
  )
}

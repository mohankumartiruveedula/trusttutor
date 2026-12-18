import { api, pages, type Answer } from '../api'

// Shows every passage the answer could use, with the scores that got it
// there, so a reader can check the answer against the source.

const fmt = (v: number | null | undefined, d = 3) => (v === null || v === undefined ? '–' : v.toFixed(d))

export default function EvidencePanel({ answer, active }: { answer: Answer; active: string | null }) {
  if (!answer.evidence.length) {
    return <p className="text-sm text-slate-500">No sources were retrieved for this mode.</p>
  }
  return (
    <div className="space-y-3">
      {answer.top_score !== null && (
        <div className="rounded-lg bg-slate-100 px-3 py-2 text-xs text-slate-600">
          Best {answer.score_kind === 'rerank' ? 're-ranker' : 'vector'} score{' '}
          <span className="font-semibold text-slate-900">{fmt(answer.top_score, 2)}</span>
          {answer.threshold !== null && (
            <>
              {' '}
              · refusal threshold <span className="font-semibold">{fmt(answer.threshold, 2)}</span>
            </>
          )}
          {answer.timings.retrieve_ms !== undefined && <> · retrieval {answer.timings.retrieve_ms} ms</>}
          {answer.timings.generate_ms !== undefined && <> · LLM {answer.timings.generate_ms} ms</>}
          {answer.timings.verify_ms !== undefined && <> · claim check {answer.timings.verify_ms} ms</>}
          {answer.cached && <> · cached</>}
        </div>
      )}
      {answer.evidence.map((e) => (
        <div
          key={e.tag}
          id={`ev-${e.tag}`}
          className={`rounded-lg border bg-white p-3 transition ${
            active === e.tag ? 'border-indigo-500 ring-2 ring-indigo-200' : e.cited ? 'border-indigo-200' : 'border-slate-200'
          }`}
        >
          <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
            <span className={`rounded px-1.5 py-0.5 font-semibold ${e.cited ? 'bg-indigo-100 text-indigo-700' : 'bg-slate-100 text-slate-500'}`}>
              {e.tag}
            </span>
            <a
              className="font-medium text-slate-700 underline decoration-slate-300 hover:text-indigo-700"
              href={api.fileUrl(e.document_id, e.page_start)}
              target="_blank"
              rel="noreferrer"
            >
              {e.filename}, {pages(e)}
            </a>
            {e.cited ? <span className="text-indigo-600">cited</span> : <span className="text-slate-400">not cited</span>}
          </div>
          {e.heading_path && <div className="mb-1 text-xs text-slate-500">{e.heading_path}</div>}
          <p className="selectable line-clamp-6 text-sm whitespace-pre-line text-slate-700">{e.text}</p>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
            <span>re-rank {fmt(e.rerank_score)}</span>
            <span>
              vector {fmt(e.vector_score)} {e.vector_rank ? `(#${e.vector_rank})` : ''}
            </span>
            <span>
              BM25 {fmt(e.bm25_score, 2)} {e.bm25_rank ? `(#${e.bm25_rank})` : ''}
            </span>
            <span>RRF {fmt(e.rrf_score, 4)}</span>
          </div>
        </div>
      ))}
    </div>
  )
}

import type { Verification } from '../api'

// Gate 3 result: every claim in the answer with whether its cited source backs it.

const STYLE: Record<string, { icon: string; cls: string; label: string }> = {
  supported: { icon: '✓', cls: 'text-emerald-700', label: 'supported' },
  unsupported: { icon: '✗', cls: 'text-rose-700', label: 'not backed by its source' },
  no_citation: { icon: '!', cls: 'text-amber-700', label: 'no citation' },
  skipped: { icon: '–', cls: 'text-slate-400', label: 'not a factual claim' },
}

export default function ClaimCheck({ v, onCite, open = false, trimmed = false }: { v: Verification; onCite?: (tag: string) => void; open?: boolean; trimmed?: boolean }) {
  const allGood = v.supported === v.checked
  return (
    <details open={open || !allGood} className="mt-4 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm">
      <summary className="cursor-pointer select-none">
        <span className={`font-medium ${allGood ? 'text-emerald-800' : 'text-amber-800'}`}>
          Claim check: {v.supported} of {v.checked} claims backed by their sources
        </span>
        <span className="ml-2 text-xs text-slate-500">
          {v.policy === 'trim'
            ? `(NLI entailment ≥ ${v.threshold}; unbacked sentences are removed, refused if under ${Math.round(v.min_supported * 100)}% are backed)`
            : `(NLI entailment ≥ ${v.threshold}, answer needs ≥ ${Math.round(v.min_supported * 100)}%)`}
        </span>
      </summary>
      <ul className="mt-2 space-y-1.5">
        {v.claims.map((c, i) => {
          const st = STYLE[c.status]
          return (
            <li key={i} className="flex gap-2">
              <span className={`w-4 shrink-0 font-bold ${st.cls}`}>{st.icon}</span>
              <span className="flex-1">
                <span className={`selectable ${c.status === 'unsupported' ? 'text-rose-800' : 'text-slate-700'} ${trimmed && (c.status === 'unsupported' || c.status === 'no_citation') ? 'line-through decoration-rose-300' : ''}`}>{c.text}</span>{' '}
                <span className="text-xs text-slate-500">
                  {trimmed && (c.status === 'unsupported' || c.status === 'no_citation') ? `removed from the answer: ${st.label}` : st.label}
                  {c.score !== null && ` · ${c.score.toFixed(2)}`}
                  {c.best_source && (
                    <>
                      {' · '}
                      {c.best_source.split('+').map((tag, j) => (
                        <span key={tag}>
                          {j > 0 && ' + '}
                          <button className="text-indigo-600 hover:underline" onClick={() => onCite?.(tag)}>
                            {tag}
                          </button>
                        </span>
                      ))}
                    </>
                  )}
                </span>
              </span>
            </li>
          )
        })}
      </ul>
    </details>
  )
}

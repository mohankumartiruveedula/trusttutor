import { ApiError } from '../api'

// Turns an error from the server, the LLM provider or the network into plain words:
// what happened, what to do, and the raw message tucked away under "Technical details".

export type Action = { label: string; onClick: () => void; primary?: boolean }
type Explained = { title: string; body: string; tone: 'warn' | 'error'; retry: boolean }

export function explain(err: unknown): Explained {
  if (typeof err === 'string') return { tone: 'warn', retry: false, title: err, body: '' }
  const e = err instanceof ApiError ? err : null
  const msg = err instanceof Error ? err.message : String(err ?? '')
  const code = e?.code
  if (code === 'topic_not_found')
    return { tone: 'warn', retry: false, title: 'This topic has moved', body: 'The topic map was refreshed after this page loaded, so this topic now sits at a different place. Reload the map and pick it again.' }
  if (code === 'final_locked') return { tone: 'warn', retry: false, title: 'The final test is still locked', body: msg }
  if (code === 'pick_topic') return { tone: 'warn', retry: false, title: 'Pick a topic first', body: msg }
  if (code === 'no_material')
    return { tone: 'warn', retry: true, title: 'Not enough material for this', body: `${msg.replace(/\s*Try again\.?\s*$/i, '')} Try again, pick a neighbouring topic, or add more notes on it in the Library.` }
  if (/failed to fetch|networkerror|load failed/i.test(msg))
    return { tone: 'error', retry: true, title: 'TrustTutor server is not running', body: 'The app cannot reach its backend. Start it with start.bat, wait for "Application startup complete", then try again.' }
  if (/429|quota|rate.?limit|resource_exhausted/i.test(msg))
    return { tone: 'warn', retry: true, title: 'The AI model is busy (free-tier limit reached)', body: 'Gemini\'s free tier allows only a few requests a minute. Wait about a minute, then press Try again.' }
  if (/api[_ ]?key|HTTP 40[13]|permission/i.test(msg))
    return { tone: 'error', retry: false, title: 'Problem with the API key', body: 'The AI provider rejected the key. Check GEMINI_API_KEY (or GROQ_API_KEY) in the .env file, then restart start.bat.' }
  if (/network error|timed? ?out|timeout|connect/i.test(msg))
    return { tone: 'warn', retry: true, title: 'Could not reach the AI model', body: 'Check your internet connection, then try again. Long lessons can take up to a minute.' }
  if (/no text|SAFETY|RECITATION|MAX_TOKENS/i.test(msg))
    return { tone: 'warn', retry: true, title: 'The AI model returned an empty reply', body: 'This happens now and then. Try again; if it keeps happening, pick a smaller topic.' }
  if (e && e.status === 404) return { tone: 'warn', retry: false, title: 'Not found', body: msg }
  return { tone: 'error', retry: true, title: 'Something went wrong', body: 'An unexpected error happened. Try again; if it repeats, the details below help find the cause.' }
}

export default function ErrorCard({ error, onRetry, actions = [], className = '' }: { error: unknown; onRetry?: () => void; actions?: Action[]; className?: string }) {
  const x = explain(error)
  const raw = error instanceof Error ? error.message : String(error ?? '')
  const all: Action[] = [...actions, ...(onRetry && x.retry ? [{ label: 'Try again', onClick: onRetry, primary: actions.length === 0 }] : [])]
  const box = x.tone === 'warn' ? 'border-amber-200 bg-amber-50' : 'border-rose-200 bg-rose-50'
  const head = x.tone === 'warn' ? 'text-amber-900' : 'text-rose-900'
  const text = x.tone === 'warn' ? 'text-amber-800' : 'text-rose-800'
  return (
    <div role="alert" className={`rounded-lg border p-4 ${box} ${className}`}>
      <div className="flex items-start gap-3">
        <span className={`mt-0.5 text-lg leading-none ${head}`}>{x.tone === 'warn' ? '⚠' : '✕'}</span>
        <div className="min-w-0 flex-1">
          <p className={`font-semibold ${head}`}>{x.title}</p>
          {x.body && <p className={`selectable mt-1 text-sm ${text}`}>{x.body}</p>}
          {all.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-2">
              {all.map((a) => (
                <button
                  key={a.label}
                  onClick={a.onClick}
                  className={a.primary ? 'rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-700' : 'rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-700 hover:bg-slate-50'}
                >
                  {a.label}
                </button>
              ))}
            </div>
          )}
          {raw && raw !== x.body && raw !== x.title && (
            <details className="mt-2 text-xs text-slate-500">
              <summary className="cursor-pointer">Technical details</summary>
              <p className="selectable mt-1 font-mono break-words">{raw}</p>
            </details>
          )}
        </div>
      </div>
    </div>
  )
}

import { useCallback, useEffect, useState } from 'react'
import { api, type Collection, type Health } from './api'
import Ask from './pages/Ask'
import History from './pages/History'
import Learn from './pages/Learn'
import Library from './pages/Library'
import KnowledgeBaseSwitcher from './components/KnowledgeBaseSwitcher'

type Tab = 'library' | 'ask' | 'learn' | 'history'

const TABS: { id: Tab; label: string }[] = [
  { id: 'library', label: 'Library' },
  { id: 'ask', label: 'Exam Prep' },
  { id: 'learn', label: 'Learn' },
  { id: 'history', label: 'History' },
]

export default function App() {
  const [tab, setTab] = useState<Tab>('library')
  const [collections, setCollections] = useState<Collection[]>([])
  const [selectedId, setSelectedId] = useState<number | null>(() => {
    const saved = localStorage.getItem('tt.collection')
    return saved ? Number(saved) : null
  })
  const [health, setHealth] = useState<Health | null>(null)
  const [offline, setOffline] = useState(false)
  const [focusCreate, setFocusCreate] = useState(0)

  const refresh = useCallback(async () => {
    try {
      const list = await api.collections()
      setCollections(list)
      setOffline(false)
      setSelectedId((cur) => (cur && list.some((c) => c.id === cur) ? cur : (list[0]?.id ?? null)))
    } catch {
      setOffline(true)
    }
  }, [])

  useEffect(() => {
    refresh()
    api.health().then(setHealth).catch(() => setOffline(true))
  }, [refresh])

  // While files are being indexed, refresh the counts every 2 s.
  const indexing = collections.some((c) => c.indexing > 0)
  useEffect(() => {
    if (!indexing) return
    const t = setInterval(refresh, 2000)
    return () => clearInterval(t)
  }, [indexing, refresh])

  useEffect(() => {
    if (selectedId) localStorage.setItem('tt.collection', String(selectedId))
  }, [selectedId])

  const selected = collections.find((c) => c.id === selectedId) ?? null
  const provider = health?.llm_provider
  const missingKey = (provider === 'gemini' || provider === 'groq') && !health?.keys[provider]

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-6 py-3">
          <div>
            <h1 className="text-lg font-bold text-slate-900">
              Trust<span className="text-indigo-600">Tutor</span>
            </h1>
            <p className="text-xs text-slate-500">Answers only from your material. No source, no answer.</p>
          </div>
          <nav className="ml-6 flex gap-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                aria-current={tab === t.id ? 'page' : undefined}
                className={`nav-tab rounded-lg px-3 py-1.5 text-sm font-medium ${tab === t.id ? 'bg-indigo-50 text-indigo-700' : 'text-slate-600 hover:bg-indigo-50/60 hover:text-indigo-700'}`}
              >
                {t.label}
              </button>
            ))}
          </nav>
          <div className="ml-auto">
            <KnowledgeBaseSwitcher
              collections={collections}
              selected={selected}
              onSelect={setSelectedId}
              onNew={() => {
                setTab('library')
                setFocusCreate((n) => n + 1)
              }}
            />
          </div>
        </div>
        {health && (
          <div className="mx-auto max-w-7xl px-6 pb-2 text-[11px] text-slate-400">
            LLM {health.llm_provider} / {health.llm_model} · embeddings {health.embed_model} · re-ranker {health.rerank_model} · verifier {health.verify_model} · {health.device.toUpperCase()}
          </div>
        )}
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {offline && (
          <p className="mb-4 rounded-lg bg-rose-50 px-4 py-3 text-sm text-rose-700">
            <span className="font-semibold">TrustTutor server is not running.</span> Start it with <code className="font-mono">start.bat</code>, wait for "Application startup complete", then refresh this page.
          </p>
        )}
        {missingKey && (
          <p className="mb-4 rounded-lg bg-amber-50 px-4 py-3 text-sm text-amber-800">
            No API key for {health?.llm_provider}. Add it to the <code className="font-mono">.env</code> file and restart the backend.
          </p>
        )}
        {tab === 'library' && <Library collections={collections} selected={selected} onSelect={setSelectedId} onChanged={refresh} focusCreate={focusCreate} />}
        {tab === 'ask' && <Ask key={selected?.id ?? 0} collection={selected} />}
        {tab === 'learn' && <Learn key={selected?.id ?? 0} collection={selected} />}
        {tab === 'history' && <History collection={selected} />}
      </main>
    </div>
  )
}

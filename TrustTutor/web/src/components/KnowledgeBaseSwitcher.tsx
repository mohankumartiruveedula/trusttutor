import { useEffect, useRef, useState } from 'react'
import type { Collection } from '../api'

// Header control: shows the active knowledge base and switches to another one.
// Ask and History always use the active knowledge base.

interface Props {
  collections: Collection[]
  selected: Collection | null
  onSelect: (id: number) => void
  onNew: () => void
}

export default function KnowledgeBaseSwitcher({ collections, selected, onSelect, onNew }: Props) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false)
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', close)
    document.addEventListener('keydown', esc)
    return () => {
      document.removeEventListener('mousedown', close)
      document.removeEventListener('keydown', esc)
    }
  }, [open])

  return (
    <div ref={ref} className="relative">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-3 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-left hover:border-indigo-400"
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span>
          <span className="block text-[10px] font-semibold tracking-wide text-slate-400 uppercase">Knowledge base</span>
          <span className="block text-sm font-medium text-slate-900">{selected?.name ?? 'None yet'}</span>
        </span>
        {selected && (
          <span className="text-xs text-slate-500">
            {selected.indexing ? 'indexing…' : `${selected.document_count} files`}
          </span>
        )}
        <span className="text-slate-400">▾</span>
      </button>

      {open && (
        <div className="absolute right-0 z-20 mt-1 w-80 rounded-xl border border-slate-200 bg-white p-1 shadow-lg" role="listbox">
          {collections.map((c) => (
            <button
              key={c.id}
              role="option"
              aria-selected={c.id === selected?.id}
              onClick={() => {
                onSelect(c.id)
                setOpen(false)
              }}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm ${
                c.id === selected?.id ? 'bg-indigo-50 text-indigo-800' : 'hover:bg-slate-50'
              }`}
            >
              <span className="font-medium">{c.name}</span>
              <span className="text-xs text-slate-500">
                {c.indexing ? 'indexing…' : `${c.document_count} files · ${c.chunk_count} chunks`}
                {c.id === selected?.id && <span className="ml-2 text-indigo-600">✓</span>}
              </span>
            </button>
          ))}
          {!collections.length && <p className="px-3 py-2 text-sm text-slate-500">No knowledge bases yet.</p>}
          <div className="my-1 border-t border-slate-100" />
          <button
            onClick={() => {
              setOpen(false)
              onNew()
            }}
            className="w-full rounded-lg px-3 py-2 text-left text-sm font-medium text-indigo-700 hover:bg-indigo-50"
          >
            + New knowledge base
          </button>
        </div>
      )}
    </div>
  )
}

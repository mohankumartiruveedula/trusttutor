import { useEffect, useState } from 'react'
import { api, GATE_LABELS, MODE_LABELS, pages, type Collection, type HistoryItem } from '../api'

// History: every question asked in this collection, with its verdict.

export default function History({ collection }: { collection: Collection | null }) {
  const [items, setItems] = useState<HistoryItem[]>([])
  const [open, setOpen] = useState<number | null>(null)

  useEffect(() => {
    if (collection) api.history(collection.id).then(setItems).catch(() => setItems([]))
  }, [collection])

  if (!collection) return <p className="text-slate-500">Pick a knowledge base first (top right).</p>
  if (!items.length) return <p className="text-slate-500">No questions asked in {collection.name} yet.</p>

  const answered = items.filter((i) => i.verdict === 'answered').length
  const refused = items.filter((i) => i.verdict === 'refused').length

  return (
    <div className="space-y-3">
      <p className="text-sm text-slate-500">
        Last {items.length} questions · {answered} answered · {refused} refused
      </p>
      {items.map((it) => (
        <div key={it.id} className="rounded-xl border border-slate-200 bg-white">
          <button onClick={() => setOpen(open === it.id ? null : it.id)} className="flex w-full items-center gap-3 px-4 py-3 text-left">
            <span
              className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                it.verdict === 'answered' ? 'bg-emerald-100 text-emerald-800' : it.verdict === 'refused' ? 'bg-amber-100 text-amber-800' : 'bg-rose-100 text-rose-800'
              }`}
            >
              {it.verdict}
            </span>
            <span className="flex-1 font-medium">{it.question}</span>
            <span className="text-xs text-slate-400">{MODE_LABELS[it.mode].split(' (')[0]}</span>
          </button>
          {open === it.id && (
            <div className="border-t border-slate-100 px-4 py-3 text-sm">
              {it.refusal_gate && <p className="mb-2 text-xs text-amber-700">{GATE_LABELS[it.refusal_gate] ?? it.refusal_gate}</p>}
              <p className="selectable whitespace-pre-line text-slate-700">{it.answer}</p>
              {it.citations.length > 0 && (
                <p className="selectable mt-2 text-xs text-slate-500">Cited: {it.citations.map((c) => `${c.tag} ${c.filename} ${pages(c)}`).join(' · ')}</p>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  )
}

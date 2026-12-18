import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type Collection, type Doc, type DocType } from '../api'
import UploadZone from '../components/UploadZone'
import ErrorCard from '../components/ErrorCard'

// Library: create knowledge bases (one per subject) and add or remove the study material in them.

interface Props {
  collections: Collection[]
  selected: Collection | null
  onSelect: (id: number) => void
  onChanged: () => void
  focusCreate?: number // changes when the header's "+ New knowledge base" is clicked
}

const TYPES: { value: DocType; label: string }[] = [
  { value: 'textbook', label: 'Textbook' },
  { value: 'notes', label: 'Notes' },
  { value: 'syllabus', label: 'Syllabus' },
  { value: 'past_paper', label: 'Past paper' },
]

export default function Library({ collections, selected, onSelect, onChanged, focusCreate }: Props) {
  const nameInput = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (focusCreate) nameInput.current?.focus()
  }, [focusCreate])
  const [name, setName] = useState('')
  const [docs, setDocs] = useState<Doc[]>([])
  const [docType, setDocType] = useState<DocType>('textbook')
  const [year, setYear] = useState('')
  const [error, setError] = useState<unknown>(null)

  const loadDocs = useCallback(async () => {
    if (!selected) return setDocs([])
    try {
      setDocs(await api.documents(selected.id))
    } catch (e) {
      setError(e)
    }
  }, [selected])

  useEffect(() => {
    loadDocs()
  }, [loadDocs])

  // Poll while any document is still being processed.
  useEffect(() => {
    if (!docs.some((d) => d.status === 'processing') && !selected?.indexing) return
    const t = setTimeout(async () => {
      await loadDocs()
      onChanged()
    }, 2000)
    return () => clearTimeout(t)
  }, [docs, loadDocs, onChanged, selected?.indexing])

  const create = async () => {
    if (!name.trim()) return
    setError(null)
    try {
      const c = await api.createCollection(name.trim())
      setName('')
      onChanged()
      onSelect(c.id)
    } catch (e) {
      setError(e)
    }
  }

  const removeDoc = async (d: Doc) => {
    if (!window.confirm(`Remove ${d.filename} from this collection?`)) return
    await api.deleteDocument(d.id)
    await loadDocs()
    onChanged()
  }

  const removeCollection = async () => {
    if (!selected || !window.confirm(`Delete the knowledge base "${selected.name}" and all its files?`)) return
    await api.deleteCollection(selected.id)
    onChanged()
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
      <section className="space-y-3">
        <h2 className="text-sm font-semibold tracking-wide text-slate-500 uppercase">Knowledge bases</h2>
        <p className="text-xs text-slate-500">One per subject. The one you pick here is the one Ask and History use.</p>
        <div className="flex gap-2">
          <input
            ref={nameInput}
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && create()}
            placeholder="New subject, e.g. Computer Networks"
            className="min-w-0 flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
          />
          <button onClick={create} className="rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700">
            Create
          </button>
        </div>
        <ul className="space-y-1">
          {collections.map((c) => (
            <li key={c.id}>
              <button
                onClick={() => onSelect(c.id)}
                className={`w-full rounded-lg px-3 py-2 text-left text-sm ${
                  selected?.id === c.id ? 'bg-indigo-50 font-medium text-indigo-800 ring-1 ring-indigo-200' : 'hover:bg-slate-100'
                }`}
              >
                <span className="flex items-center justify-between">
                  {c.name}
                  {selected?.id === c.id && <span className="text-[10px] font-semibold tracking-wide text-indigo-600 uppercase">Active</span>}
                </span>
                <span className="block text-xs font-normal text-slate-500">
                  {c.indexing ? `indexing ${c.indexing} file${c.indexing > 1 ? 's' : ''}…` : `${c.document_count} files · ${c.chunk_count} chunks`}
                </span>
              </button>
            </li>
          ))}
          {!collections.length && <li className="text-sm text-slate-500">Create a knowledge base for each subject, then drop its PDFs in.</li>}
        </ul>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        {!selected ? (
          <p className="text-slate-500">Create a knowledge base on the left, then drop the subject's PDFs here.</p>
        ) : (
          <>
            <div className="mb-4 flex items-start justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold">{selected.name}</h2>
                <p className="text-sm text-slate-500">Add any material you trust. Answers in this knowledge base come only from these files.</p>
              </div>
              <button onClick={removeCollection} className="text-sm text-rose-600 hover:underline">
                Delete knowledge base
              </button>
            </div>

            <div className="mb-5 space-y-3">
              <div className="flex flex-wrap items-end gap-3">
                <label className="text-sm">
                  <span className="mb-1 block text-xs text-slate-500">Material type for the next upload</span>
                  <select value={docType} onChange={(e) => setDocType(e.target.value as DocType)} className="rounded-lg border border-slate-300 px-2 py-2">
                    {TYPES.map((t) => (
                      <option key={t.value} value={t.value}>
                        {t.label}
                      </option>
                    ))}
                  </select>
                </label>
                {docType === 'past_paper' && (
                  <label className="text-sm">
                    <span className="mb-1 block text-xs text-slate-500">Year</span>
                    <input value={year} onChange={(e) => setYear(e.target.value.replace(/\D/g, ''))} placeholder="2024" className="w-24 rounded-lg border border-slate-300 px-2 py-2" />
                  </label>
                )}
              </div>
              <UploadZone
                key={selected.id}
                collectionId={selected.id}
                docType={docType}
                year={year ? Number(year) : undefined}
                onUploaded={() => {
                  loadDocs()
                  onChanged()
                }}
              />
              {selected.indexing > 0 && (
                <p className="rounded-lg bg-indigo-50 px-3 py-2 text-sm text-indigo-800">
                  Reading and indexing {selected.indexing} file{selected.indexing > 1 ? 's' : ''}… New files are searchable once this finishes.
                </p>
              )}
            </div>

            {error ? <ErrorCard className="mb-3" error={error} /> : null}

            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-left text-xs text-slate-500">
                  <th className="py-2">File</th>
                  <th>Type</th>
                  <th>Pages</th>
                  <th>Chunks</th>
                  <th>Status</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => (
                  <tr key={d.id} className="border-b border-slate-100">
                    <td className="py-2">
                      <a href={api.fileUrl(d.id)} target="_blank" rel="noreferrer" className="hover:text-indigo-700 hover:underline">
                        {d.filename}
                      </a>
                    </td>
                    <td className="capitalize">
                      {d.doc_type.replace('_', ' ')}
                      {d.year ? ` ${d.year}` : ''}
                    </td>
                    <td>
                      {d.pages || '–'}
                      {d.ocr_pages ? <span className="text-xs text-slate-500"> ({d.ocr_pages} OCR)</span> : null}
                    </td>
                    <td>{d.chunk_count || '–'}</td>
                    <td>
                      {d.status === 'ready' && <span className="text-emerald-700">Ready</span>}
                      {d.status === 'processing' && <span className="text-amber-700">Processing…</span>}
                      {d.status === 'failed' && (
                        <span className="text-rose-700" title={d.error ?? ''}>
                          Failed: {d.error}
                        </span>
                      )}
                    </td>
                    <td className="text-right">
                      <button onClick={() => removeDoc(d)} className="text-xs text-slate-500 hover:text-rose-600">
                        Remove
                      </button>
                    </td>
                  </tr>
                ))}
                {!docs.length && (
                  <tr>
                    <td colSpan={6} className="py-6 text-center text-slate-500">
                      No files yet. Drop the subject's PDFs above.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </>
        )}
      </section>
    </div>
  )
}

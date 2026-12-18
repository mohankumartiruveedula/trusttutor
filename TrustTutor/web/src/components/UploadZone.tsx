import { useRef, useState } from 'react'
import { api, type DocType } from '../api'

// Drag-and-drop (or pick files / a whole folder) to add study material to a knowledge base.
// Files upload one after another with a progress bar each; reading and indexing then
// happen on the server, and the file table below shows when each file is ready.

const ACCEPT = ['.pdf', '.txt', '.md', '.markdown']
const accepted = (f: File) => ACCEPT.some((ext) => f.name.toLowerCase().endsWith(ext))

type ItemState = 'queued' | 'uploading' | 'done' | 'duplicate' | 'error'
interface Item {
  key: string
  name: string
  size: number
  progress: number
  state: ItemState
  message?: string
}

interface Props {
  collectionId: number
  docType: DocType
  year?: number
  onUploaded: () => void
}

const mb = (n: number) => (n < 1024 * 1024 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`)

export default function UploadZone({ collectionId, docType, year, onUploaded }: Props) {
  const [items, setItems] = useState<Item[]>([])
  const [over, setOver] = useState(false)
  const [skipped, setSkipped] = useState<string[]>([])
  const busy = useRef(false)
  const queue = useRef<{ key: string; file: File; cid: number }[]>([])
  const fileInput = useRef<HTMLInputElement>(null)
  const folderInput = useRef<HTMLInputElement>(null)

  const patch = (key: string, p: Partial<Item>) => setItems((list) => list.map((it) => (it.key === key ? { ...it, ...p } : it)))

  const pump = async () => {
    if (busy.current) return
    busy.current = true
    while (queue.current.length) {
      const { key, file, cid } = queue.current.shift()!
      patch(key, { state: 'uploading' })
      try {
        const doc = await api.uploadWithProgress(cid, file, docType, year, (pct) => patch(key, { progress: pct }))
        patch(key, doc.duplicate ? { state: 'duplicate', progress: 100, message: 'already in this knowledge base' } : { state: 'done', progress: 100 })
      } catch (e) {
        patch(key, { state: 'error', message: (e as Error).message })
      }
      onUploaded()
    }
    busy.current = false
  }

  const add = (files: FileList | File[] | null) => {
    if (!files) return
    const all = Array.from(files)
    const ok = all.filter(accepted)
    setSkipped(all.filter((f) => !accepted(f)).map((f) => f.name))
    const fresh = ok.map((file) => ({ key: `${file.name}-${file.size}-${Math.random().toString(36).slice(2)}`, file, cid: collectionId }))
    setItems((list) => [
      ...list.filter((it) => it.state === 'queued' || it.state === 'uploading'),
      ...fresh.map(({ key, file }) => ({ key, name: file.name, size: file.size, progress: 0, state: 'queued' as ItemState })),
    ])
    queue.current.push(...fresh)
    pump()
  }

  const active = items.filter((i) => i.state === 'queued' || i.state === 'uploading').length

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setOver(false)
          add(e.dataTransfer.files)
        }}
        className={`flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
          over ? 'border-indigo-500 bg-indigo-50' : 'border-slate-300 bg-slate-50'
        }`}
      >
        <p className="text-sm font-medium text-slate-700">Drop subject PDFs here</p>
        <p className="text-xs text-slate-500">PDF, TXT or Markdown · any number of files · scanned PDFs need Tesseract for OCR</p>
        <div className="flex gap-2">
          <button onClick={() => fileInput.current?.click()} className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700">
            Choose files
          </button>
          <button onClick={() => folderInput.current?.click()} className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:border-indigo-400">
            Choose a folder
          </button>
        </div>
        <input
          ref={fileInput}
          type="file"
          multiple
          accept={ACCEPT.join(',')}
          className="hidden"
          onChange={(e) => {
            add(e.target.files)
            e.target.value = ''
          }}
        />
        <input
          ref={folderInput}
          type="file"
          multiple
          className="hidden"
          // non-standard attribute supported by Chrome, Edge and Firefox: pick a whole folder
          {...({ webkitdirectory: '' } as Record<string, string>)}
          onChange={(e) => {
            add(e.target.files)
            e.target.value = ''
          }}
        />
      </div>

      {skipped.length > 0 && (
        <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
          Skipped {skipped.length} file{skipped.length > 1 ? 's' : ''} that are not PDF, TXT or MD: {skipped.slice(0, 5).join(', ')}
          {skipped.length > 5 ? '…' : ''}
        </p>
      )}

      {items.length > 0 && (
        <div className="rounded-lg border border-slate-200">
          <div className="flex items-center justify-between border-b border-slate-100 px-3 py-2 text-xs text-slate-500">
            <span>{active ? `Uploading ${active} file${active > 1 ? 's' : ''}…` : 'Uploads finished. Reading and indexing continue below.'}</span>
            {!active && (
              <button onClick={() => setItems([])} className="hover:text-slate-800">
                Clear
              </button>
            )}
          </div>
          <ul className="max-h-48 divide-y divide-slate-100 overflow-auto">
            {items.map((it) => (
              <li key={it.key} className="flex items-center gap-3 px-3 py-1.5 text-xs">
                <span className="min-w-0 flex-1 truncate" title={it.name}>
                  {it.name} <span className="text-slate-400">· {mb(it.size)}</span>
                </span>
                {it.state === 'uploading' || it.state === 'queued' ? (
                  <span className="h-1.5 w-32 overflow-hidden rounded bg-slate-200">
                    <span className="block h-full bg-indigo-500 transition-all" style={{ width: `${it.progress}%` }} />
                  </span>
                ) : null}
                <span
                  className={`w-36 text-right ${
                    it.state === 'error' ? 'text-rose-700' : it.state === 'duplicate' ? 'text-amber-700' : it.state === 'done' ? 'text-emerald-700' : 'text-slate-500'
                  }`}
                  title={it.message}
                >
                  {it.state === 'queued' && 'waiting'}
                  {it.state === 'uploading' && `${it.progress}%`}
                  {it.state === 'done' && 'uploaded'}
                  {it.state === 'duplicate' && 'skipped (duplicate)'}
                  {it.state === 'error' && `failed: ${it.message}`}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

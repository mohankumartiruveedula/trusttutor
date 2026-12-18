import { Fragment, type ReactNode } from 'react'
import { pages, type Evidence } from '../api'

// Renders the model's answer: paragraphs, bullet lists, headings, **bold**,
// and every [S1] tag as a clickable citation chip showing file and page.

interface Props {
  text: string
  evidence: Evidence[]
  onCite?: (tag: string) => void
}

const TAG = /\[S(\d+)(?:\s*,\s*S?(\d+))*\]/g

function inline(text: string, evidence: Evidence[], onCite?: (t: string) => void): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  for (const m of text.matchAll(TAG)) {
    const idx = m.index ?? 0
    if (idx > last) out.push(...bold(text.slice(last, idx), out.length))
    const nums = m[0].match(/\d+/g) ?? []
    nums.forEach((n, i) => {
      const ev = evidence.find((e) => e.tag === `S${n}`)
      out.push(
        <button
          key={`c${idx}-${i}`}
          type="button"
          onClick={() => onCite?.(`S${n}`)}
          title={ev ? `${ev.filename}, ${pages(ev)}${ev.heading_path ? ` · ${ev.heading_path}` : ''}` : 'Unknown source'}
          className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0 align-baseline text-xs font-semibold ${
            ev ? 'bg-indigo-100 text-indigo-700 hover:bg-indigo-200' : 'bg-rose-100 text-rose-700'
          }`}
        >
          S{n}
          {ev && <span className="ml-1 font-normal text-indigo-500">{pages(ev)}</span>}
        </button>,
      )
    })
    last = idx + m[0].length
  }
  if (last < text.length) out.push(...bold(text.slice(last), out.length))
  return out
}

function bold(text: string, keyBase: number): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith('**') && part.endsWith('**') ? (
      <strong key={`b${keyBase}-${i}`}>{part.slice(2, -2)}</strong>
    ) : (
      <Fragment key={`t${keyBase}-${i}`}>{part}</Fragment>
    ),
  )
}

export default function AnswerText({ text, evidence, onCite }: Props) {
  const lines = text.split('\n')
  const blocks: ReactNode[] = []
  let list: string[] = []
  const flushList = () => {
    if (list.length) {
      blocks.push(
        <ul key={`ul${blocks.length}`} className="my-2 list-disc space-y-1 pl-6">
          {list.map((li, i) => (
            <li key={i}>{inline(li, evidence, onCite)}</li>
          ))}
        </ul>,
      )
      list = []
    }
  }
  for (const raw of lines) {
    const line = raw.trim()
    const bullet = line.match(/^([-*•]|\d+[.)])\s+(.*)$/)
    const heading = line.match(/^#{1,4}\s+(.*)$/)
    if (bullet) {
      list.push(bullet[2])
      continue
    }
    flushList()
    if (!line) continue
    if (heading) {
      blocks.push(
        <h4 key={`h${blocks.length}`} className="mt-3 mb-1 font-semibold text-slate-900">
          {inline(heading[1], evidence, onCite)}
        </h4>,
      )
    } else {
      blocks.push(
        <p key={`p${blocks.length}`} className="my-2 leading-relaxed">
          {inline(line, evidence, onCite)}
        </p>,
      )
    }
  }
  flushList()
  return <div className="selectable text-[15px] text-slate-800">{blocks}</div>
}

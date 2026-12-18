import { useState } from 'react'

// Small "Copy" button: copies the given text and shows "Copied" for a moment.

export default function CopyButton({ text, label = 'Copy answer' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      // older browsers / non-secure origins: fall back to a hidden textarea
      const ta = document.createElement('textarea')
      ta.value = text
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      ta.remove()
    }
    setDone(true)
    setTimeout(() => setDone(false), 1500)
  }
  return (
    <button onClick={copy} className="ml-auto rounded-md border border-slate-300 px-2 py-0.5 text-xs text-slate-600 hover:border-indigo-400 hover:text-indigo-700">
      {done ? 'Copied ✓' : label}
    </button>
  )
}

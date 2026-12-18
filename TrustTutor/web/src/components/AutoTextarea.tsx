import { useLayoutEffect, useRef, type TextareaHTMLAttributes } from 'react'

// A text box that starts at its default height (rows) and grows as you type, instead of a
// drag handle. Past maxHeight it scrolls.
export default function AutoTextarea({ maxHeight = 400, className = '', value, ...rest }: TextareaHTMLAttributes<HTMLTextAreaElement> & { maxHeight?: number }) {
  const ref = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto' // shrink back to the rows default first, then fit the content
    const h = Math.min(el.scrollHeight + 2, maxHeight)
    el.style.height = `${Math.max(h, el.clientHeight)}px`
    el.style.overflowY = el.scrollHeight + 2 > maxHeight ? 'auto' : 'hidden'
  }, [value, maxHeight])
  return <textarea ref={ref} value={value} className={`resize-none ${className}`} {...rest} />
}

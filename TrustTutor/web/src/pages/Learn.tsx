import { useCallback, useEffect, useRef, useState } from 'react'
import { api, learnApi, pages, type Collection, type Lesson, type Mastery, type Quiz, type FinalStatus, type QuizResult, type SavedLearn, type Topic, type Unit } from '../api'
import AnswerText from '../components/AnswerText'
import ClaimCheck from '../components/ClaimCheck'
import ErrorCard from '../components/ErrorCard'
import AutoTextarea from '../components/AutoTextarea'

// Learn mode: topic map (units -> topics with pages) -> lesson plan -> lesson that covers
// every concept -> quiz on those concepts, checked against the source -> revise what was
// missed. Same rule as Exam Prep: no source, no answer.

type Selected = { key: string; title: string; chapter: string; pages?: [number, number]; mastery: Mastery | null; whole: boolean; final?: boolean }
const FINAL: Selected = { key: 'final', title: 'Final test', chapter: 'All units', mastery: null, whole: true, final: true }
type Kind = 'lesson' | 'quiz' | 'result'
// Everything produced for a topic is kept (here and on the server), so switching topics,
// tabs or reloading never loses a lesson, a half-done quiz or a result.
type TopicState = { lesson: Lesson | null; quiz: Quiz | null; result: QuizResult | null; show: Kind | null }
const EMPTY: TopicState = { lesson: null, quiz: null, result: null, show: null }

function MasteryBadge({ m }: { m: Mastery | null }) {
  if (!m) return <span className="h-2 w-2 shrink-0 rounded-full bg-slate-300" title="Not quizzed yet" />
  const pct = Math.round(m.ratio * 100)
  return (
    <span
      className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${m.weak ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'}`}
      title={`Last quiz: ${m.score} of ${m.total} (${m.attempts} attempt${m.attempts > 1 ? 's' : ''})`}
    >
      {pct}%
    </span>
  )
}

export default function Learn({ collection }: { collection: Collection | null }) {
  const [units, setUnits] = useState<Unit[] | null>(null)
  const [prereq, setPrereq] = useState<Record<string, string[]>>({})
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const [sel, setSel] = useState<Selected | null>(null)
  const [store, setStore] = useState<Record<string, TopicState>>({})
  const [busyFor, setBusyFor] = useState<Record<string, string>>({})
  const [errorFor, setErrorFor] = useState<Record<string, { error: unknown; retry: () => void }>>({})
  const [error, setError] = useState<unknown>(null)
  const [finalSt, setFinalSt] = useState<FinalStatus | null>(null)
  const drafts = useRef<Record<number, (number | string | null)[]>>({})
  const selKey = collection ? `learn.sel.${collection.id}` : ''

  const load = useCallback(async (): Promise<Unit[] | null> => {
    if (!collection) return null
    setError(null)
    try {
      const list = await learnApi.topics(collection.id)
      setUnits(list)
      learnApi.finalStatus(collection.id).then(setFinalSt).catch(() => setFinalSt(null))
      setOpen((o) => (Object.keys(o).length || !list.length ? o : { [list[0].key]: true }))
      return list
    } catch (e) {
      setError(e)
      return null
    }
  }, [collection])

  useEffect(() => {
    load()
  }, [load])

  // reopen the topic that was open last time
  useEffect(() => {
    if (!units || sel || !selKey) return
    const saved = localStorage.getItem(selKey)
    if (!saved) return
    if (saved === FINAL.key) return pick(FINAL)
    for (const u of units) {
      if (u.key === saved) return pick({ key: u.key, title: u.title, chapter: u.filename, mastery: u.mastery, whole: true })
      const t = u.topics.find((x) => x.key === saved)
      if (t) setOpen((o) => ({ ...o, [u.key]: true }))
      if (t) return pick({ key: t.key, title: t.title, chapter: u.title, pages: t.pages, mastery: t.mastery, whole: false })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [units])

  useEffect(() => {
    if (collection) learnApi.prerequisites(collection.id).then(setPrereq).catch(() => setPrereq({}))
  }, [collection])

  if (!collection) return <p className="text-slate-500">Pick a knowledge base first (top right).</p>
  if (error && !units) return <ErrorCard error={error} onRetry={load} />
  if (!units) return <p className="text-slate-500">Building the topic map from your material… The first time, the AI reads an index of every page (a few minutes for a whole textbook on the free tier). After that the map is saved and opens instantly.</p>
  if (!units.length) return <p className="text-slate-500">No material in {collection.name} yet. Add files in the Library.</p>

  const weak: (Topic & { chapter: string })[] = units.flatMap((c) => c.topics.filter((t) => t.mastery?.weak).map((t) => ({ ...t, chapter: c.title })))

  const patch = (key: string, p: Partial<TopicState>) => setStore((st) => ({ ...st, [key]: { ...(st[key] ?? EMPTY), ...p } }))

  function pick(s: Selected) {
    setSel(s)
    if (selKey) localStorage.setItem(selKey, s.key)
    if (!collection) return
    const autoExplain = !s.whole && !s.final && !busyFor[s.key]
    if (store[s.key]) {
      if (autoExplain && !store[s.key].lesson && !store[s.key].quiz && !store[s.key].result) explain(s.key)
      return
    }
    learnApi
      .saved(collection.id, s.key)
      .then((v: SavedLearn) => {
        setStore((st) => (st[s.key] ? st : { ...st, [s.key]: { lesson: v.lesson, quiz: v.quiz, result: v.result, show: v.last } }))
        // opening a topic explains it, unless a lesson for it is already saved
        if (autoExplain && !v.lesson) explain(s.key)
      })
      .catch(() => autoExplain && explain(s.key))
  }

  // runs for one topic; the answer lands on that topic even if you moved on meanwhile
  const run = async (key: string, label: string, kind: Kind, fn: () => Promise<Lesson | Quiz | QuizResult>) => {
    setBusyFor((b) => ({ ...b, [key]: label }))
    setErrorFor(({ [key]: _, ...rest }) => rest)
    try {
      const value = await fn()
      if (kind === 'lesson' && (value as Lesson).verdict === 'error') throw new Error((value as Lesson).refusal_reason ?? 'The lesson could not be written.')
      patch(key, kind === 'quiz' ? { quiz: value as Quiz, result: null, show: 'quiz' } : { [kind]: value, show: kind })
    } catch (e) {
      setErrorFor((m) => ({ ...m, [key]: { error: e, retry: () => run(key, label, kind, fn) } }))
    } finally {
      setBusyFor(({ [key]: _, ...rest }) => rest)
    }
  }

  function explain(key: string, revise = false, focus?: string[]) {
    run(key, revise ? 'Preparing a revision lesson on what you missed…' : 'Explaining this topic: planning the lesson and writing it from these pages… (about 10–30 s)', 'lesson', () =>
      learnApi.teach(collection!.id, key, revise, focus),
    )
  }

  const teach = (revise = false, focus?: string[]) => sel && explain(sel.key, revise, focus)
  const quiz = () => {
    if (!sel) return
    const key = sel.key
    if (sel.final)
      return run(key, 'Writing your final test: one question from each of up to 15 topics, weakest first, each checked against the book… (up to a minute)', 'quiz', () =>
        learnApi.final(collection.id),
      )
    run(key, sel.whole ? 'Writing a unit quiz from each topic\'s lesson plan… (first time can take a minute)' : 'Writing one question per concept and checking each against the book…', 'quiz', () =>
      learnApi.quiz(collection.id, key),
    )
  }
  // after "This topic has moved": fetch the current map and reopen the topic with the same name
  const reloadMap = async () => {
    const old = sel
    const list = await load()
    if (!old || !list) return
    if (old) setErrorFor(({ [old.key]: _, ...rest }) => rest)
    for (const u of list) {
      const t = u.topics.find((x) => x.title === old.title && (old.whole || u.title === old.chapter)) ?? u.topics.find((x) => x.title === old.title)
      if (u.title === old.title && old.whole) return pick({ key: u.key, title: u.title, chapter: u.filename, mastery: u.mastery, whole: true })
      if (t && !old.whole) {
        setOpen((o) => ({ ...o, [u.key]: true }))
        return pick({ key: t.key, title: t.title, chapter: u.title, pages: t.pages, mastery: t.mastery, whole: false })
      }
    }
    setSel(null)
  }
  const cur = sel ? (store[sel.key] ?? EMPTY) : EMPTY
  const busy = sel ? busyFor[sel.key] : undefined
  const topicError = sel ? errorFor[sel.key] : undefined

  return (
    <div className="grid gap-6 lg:grid-cols-[340px_minmax(0,1fr)]">
      <aside className="space-y-4">
        {finalSt && finalSt.total > 0 && (
          <section className={`rounded-xl border p-3 ${finalSt.unlocked ? 'border-indigo-200 bg-indigo-50' : 'border-slate-200 bg-white'}`}>
            <div className="flex items-center gap-2">
              <span className="text-base">{finalSt.unlocked ? '🏁' : '🔒'}</span>
              <h3 className="flex-1 text-xs font-semibold tracking-wide text-slate-600 uppercase">Final test</h3>
              {finalSt.last && <span className="text-xs font-semibold text-slate-600">Last: {Math.round(finalSt.last.ratio * 100)}%</span>}
            </div>
            {finalSt.unlocked ? (
              <>
                <p className="mt-1 text-xs text-slate-600">All topic quizzes done. Test yourself on the whole subject.</p>
                <button onClick={() => pick(FINAL)} className="mt-2 w-full rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-700">
                  {finalSt.last ? 'Open final test' : 'Go to final test'}
                </button>
              </>
            ) : (
              <>
                <p className="mt-1 text-xs text-slate-600">
                  Unlocks after you finish a quiz in every topic: {finalSt.done} of {finalSt.total} done.
                </p>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-200">
                  <div className="h-full rounded-full bg-indigo-500" style={{ width: `${(finalSt.done / finalSt.total) * 100}%` }} />
                </div>
                {finalSt.remaining.length > 0 && (
                  <p className="mt-1.5 text-[11px] text-slate-500">
                    Next: {finalSt.remaining.join(' · ')}
                    {finalSt.total - finalSt.done > finalSt.remaining.length ? ' …' : ''}
                  </p>
                )}
              </>
            )}
          </section>
        )}

        {weak.length > 0 && (
          <section className="rounded-xl border border-amber-200 bg-amber-50 p-3">
            <h3 className="mb-2 text-xs font-semibold tracking-wide text-amber-800 uppercase">Revise these ({weak.length})</h3>
            <ul className="space-y-1">
              {weak.map((t) => (
                <li key={t.key}>
                  <button onClick={() => pick({ key: t.key, title: t.title, chapter: t.chapter, pages: t.pages, mastery: t.mastery, whole: false })} className="flex w-full items-center gap-2 text-left text-sm text-amber-900 hover:underline">
                    <span className="flex-1 truncate">{t.title}</span>
                    <MasteryBadge m={t.mastery} />
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        <section className="rounded-xl border border-slate-200 bg-white p-3">
          <h3 className="mb-1 text-xs font-semibold tracking-wide text-slate-500 uppercase">Topic map</h3>
          <p className="mb-2 text-xs text-slate-500">Units and topics read from your material, in page order.</p>
          <ul className="space-y-1">
            {units.map((c) => (
              <li key={c.key}>
                <div className="flex items-center gap-1">
                  <button onClick={() => setOpen((o) => ({ ...o, [c.key]: !o[c.key] }))} className="w-5 text-slate-400" aria-label="Expand">
                    {open[c.key] ? '▾' : '▸'}
                  </button>
                  <button
                    onClick={() => {
                      setOpen((o) => ({ ...o, [c.key]: true }))
                      pick({ key: c.key, title: c.title, chapter: c.filename, mastery: c.mastery, whole: true })
                    }}
                    className={`flex flex-1 items-center gap-2 rounded-md px-1.5 py-1 text-left text-sm font-medium ${sel?.key === c.key ? 'bg-indigo-50 text-indigo-800' : 'hover:bg-slate-50'}`}
                  >
                    <span className="flex-1">{c.title}</span>
                    <span className="text-[10px] font-normal text-slate-400">
                      {c.topics.filter((t) => t.mastery && !t.mastery.weak).length}/{c.topics.length}
                    </span>
                    {c.mastery && <MasteryBadge m={c.mastery} />}
                  </button>
                </div>
                {prereq[c.title]?.length > 0 && open[c.key] && <p className="ml-7 text-[11px] text-slate-400">Read first: {prereq[c.title].join(' · ')}</p>}
                {open[c.key] && (
                  <ul className="mt-1 ml-6 space-y-0.5 border-l border-slate-100 pl-2">
                    {c.topics.map((t) => (
                      <li key={t.key}>
                        <button
                          onClick={() => pick({ key: t.key, title: t.title, chapter: c.title, pages: t.pages, mastery: t.mastery, whole: false })}
                          className={`flex w-full items-center gap-2 rounded-md px-1.5 py-1 text-left text-[13px] ${sel?.key === t.key ? 'bg-indigo-50 text-indigo-800' : 'text-slate-700 hover:bg-slate-50'}`}
                        >
                          <span className="flex-1">
                            {t.title}
                            <span className="ml-1 text-[10px] text-slate-400">{pages({ page_start: t.pages[0], page_end: t.pages[1] })}</span>
                          </span>
                          <MasteryBadge m={t.mastery} />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
        </section>
      </aside>

      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-5">
        {!sel ? (
          <div className="py-10 text-center text-slate-500">
            <p className="font-medium text-slate-700">Pick a topic on the left to start.</p>
            <p className="mt-1 text-sm">Click a topic to get its lesson → Start Quiz → revise what you missed → final test once every topic is quizzed. Each lesson covers every concept on the topic's pages, and the quiz asks about exactly those concepts.</p>
          </div>
        ) : (
          <>
            <div className="mb-4 flex flex-wrap items-start gap-3">
              <div className="flex-1">
                <p className="text-xs text-slate-500">{sel.final ? 'Whole subject · every unit' : sel.whole ? `Whole unit · ${sel.chapter}` : sel.chapter}</p>
                <h2 className="text-lg font-semibold">{sel.title}</h2>
                {sel.pages && <p className="text-xs text-slate-500">{pages({ page_start: sel.pages[0], page_end: sel.pages[1] })}</p>}
              </div>
              <div className="flex gap-2">
                {sel.final ? (
                  <button
                    disabled={!!busy || !finalSt?.unlocked}
                    onClick={quiz}
                    title={finalSt?.unlocked ? '' : 'Finish a quiz in every topic first'}
                    className="rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:bg-slate-400"
                  >
                    {cur.quiz || cur.result ? 'Start New Final Test' : 'Start Final Test'}
                  </button>
                ) : (
                  <button disabled={!!busy} onClick={quiz} className="rounded-lg border border-indigo-300 px-3 py-2 text-sm font-medium text-indigo-700 hover:bg-indigo-50 disabled:opacity-50">
                    {sel.whole ? 'Start Unit Quiz' : 'Start Quiz'}
                  </button>
                )}
                {!sel.whole && sel.mastery?.weak && (
                  <button disabled={!!busy} onClick={() => teach(true)} className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50">
                    Revise
                  </button>
                )}
              </div>
            </div>

            {(cur.lesson || cur.quiz || cur.result) && (
              <div className="mb-4 flex gap-1 border-b border-slate-200">
                {(['lesson', 'quiz', 'result'] as Kind[])
                  .filter((k) => cur[k])
                  .map((k) => (
                    <button
                      key={k}
                      onClick={() => patch(sel.key, { show: k })}
                      className={`-mb-px border-b-2 px-3 py-1.5 text-sm ${cur.show === k ? 'border-indigo-600 font-medium text-indigo-700' : 'border-transparent text-slate-500 hover:text-slate-800'}`}
                    >
                      {k === 'lesson' ? 'Lesson' : k === 'quiz' ? 'Quiz' : 'Quiz result'}
                    </button>
                  ))}
              </div>
            )}
            {busy && <p className="mb-3 rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">{busy}</p>}
            {topicError && !busy && (
              <ErrorCard
                className="mb-3"
                error={topicError.error}
                onRetry={topicError.retry}
                actions={(topicError.error as { code?: string })?.code === 'topic_not_found' ? [{ label: 'Reload topic map', onClick: reloadMap, primary: true }] : []}
              />
            )}
            {!busy && cur.show === 'lesson' && cur.lesson && <LessonView lesson={cur.lesson} onRetry={() => explain(sel.key)} />}
            {!busy && cur.show === 'quiz' && cur.quiz && (
              <QuizView
                key={cur.quiz.quiz_id}
                quiz={cur.quiz}
                initial={drafts.current[cur.quiz.quiz_id]}
                onChange={(a) => (drafts.current[cur.quiz!.quiz_id] = a)}
                onSubmit={(answers) => {
                  const q = cur.quiz!
                  run(sel.key, 'Marking your answers…', 'result', async () => {
                    const result = await learnApi.submit(q.quiz_id, answers)
                    await load()
                    return result
                  })
                }}
              />
            )}
            {!busy && cur.show === 'result' && cur.result && (
              <ResultView result={cur.result} onRetry={quiz} final={sel.final} onRevise={sel.whole ? undefined : (missed) => teach(true, missed)} />
            )}
          </>
        )}
      </section>
    </div>
  )
}

function LessonView({ lesson, onRetry }: { lesson: Lesson; onRetry: () => void }) {
  if (lesson.verdict !== 'answered') {
    return (
      <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
        <p className="font-semibold text-amber-900">{lesson.answer}</p>
        <p className="selectable mt-1 text-sm text-amber-800">{lesson.refusal_reason}</p>
        <button onClick={onRetry} className="mt-3 rounded-lg border border-amber-300 bg-white px-3 py-1.5 text-sm text-amber-900 hover:bg-amber-100">
          Explain again
        </button>
      </div>
    )
  }
  return (
    <div>
      {lesson.concepts.length > 0 && (
        <div className="mb-4 rounded-lg bg-slate-50 px-3 py-2">
          <p className="mb-1 text-xs font-semibold tracking-wide text-slate-500 uppercase">In this lesson ({lesson.concepts.length} concepts)</p>
          <ol className="grid gap-x-4 gap-y-0.5 text-sm sm:grid-cols-2">
            {lesson.concepts.map((c, i) => (
              <li key={c.name} title={c.summary} className="flex items-start gap-1.5">
                <span className={c.covered === false ? 'text-amber-600' : 'text-emerald-600'}>{c.covered === false ? '–' : '✓'}</span>
                <span className={c.covered === false ? 'text-slate-500' : 'text-slate-800'}>
                  {i + 1}. {c.name}
                  {c.covered === false && <span className="text-xs text-amber-700"> (removed by the claim check)</span>}
                </span>
              </li>
            ))}
          </ol>
        </div>
      )}
      {lesson.coverage && !lesson.coverage.complete && (
        <p className="mb-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
          This topic is long: the lesson read its first {lesson.coverage.chunks_read} of {lesson.coverage.chunks_total} passages (up to page{' '}
          {lesson.coverage.last_page_read}). Pick a smaller topic for the rest.
        </p>
      )}
      <AnswerText text={lesson.answer} evidence={lesson.evidence} />
      {lesson.removed_claims && lesson.removed_claims.length > 0 && (
        <p className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
          {lesson.removed_claims.length} sentence{lesson.removed_claims.length > 1 ? 's were' : ' was'} removed because the cited pages do not back {lesson.removed_claims.length > 1 ? 'them' : 'it'}.
        </p>
      )}
      {lesson.verification && <ClaimCheck v={lesson.verification} trimmed={!!lesson.removed_claims?.length} />}
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer text-xs font-medium text-slate-600">Pages this lesson used ({lesson.evidence.length})</summary>
        <ul className="mt-2 space-y-2">
          {lesson.evidence.map((e) => (
            <li key={e.tag} className="rounded-lg border border-slate-200 p-2">
              <a href={api.fileUrl(e.document_id, e.page_start)} target="_blank" rel="noreferrer" className="text-xs font-medium text-indigo-700 hover:underline">
                {e.tag} · {e.filename}, {pages(e)}
              </a>
              <p className="selectable mt-1 line-clamp-4 text-xs whitespace-pre-line text-slate-600">{e.text}</p>
            </li>
          ))}
        </ul>
      </details>
    </div>
  )
}

function QuizView({
  quiz,
  initial,
  onChange,
  onSubmit,
}: {
  quiz: Quiz
  initial?: (number | string | null)[]
  onChange: (answers: (number | string | null)[]) => void
  onSubmit: (answers: (number | string | null)[]) => void
}) {
  const [answers, setAnswers] = useState<(number | string | null)[]>(() => initial ?? quiz.questions.map(() => null))
  const set = (i: number, v: number | string) =>
    setAnswers((a) => {
      const next = a.map((x, j) => (j === i ? v : x))
      onChange(next)
      return next
    })
  const done = answers.every((a) => a !== null && a !== '')
  return (
    <div className="space-y-4">
      <p className="text-xs text-slate-500">
        {quiz.questions.length} questions, {quiz.topic_key === 'final' ? 'one from each of your topics (weakest first)' : 'one per concept the lesson teaches'}. Every answer was checked against your material before being shown
        {quiz.dropped_unverified > 0 ? `; ${quiz.dropped_unverified} question${quiz.dropped_unverified > 1 ? 's' : ''} the book could not back ${quiz.dropped_unverified > 1 ? 'were' : 'was'} thrown away` : ''}.
      </p>
      {quiz.questions.map((q) => (
        <div key={q.index} className="rounded-lg border border-slate-200 p-4">
          {q.concept && <p className="mb-1 text-[11px] font-semibold tracking-wide text-indigo-600 uppercase">{q.concept}</p>}
          <p className="mb-2 font-medium">
            {q.index + 1}. {q.question}
          </p>
          {q.type === 'mcq' ? (
            <div className="space-y-1.5">
              {q.options!.map((o, oi) => (
                <label key={oi} className={`flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-sm ${answers[q.index] === oi ? 'bg-indigo-50' : 'hover:bg-slate-50'}`}>
                  <input type="radio" name={`q${q.index}`} checked={answers[q.index] === oi} onChange={() => set(q.index, oi)} />
                  {o}
                </label>
              ))}
            </div>
          ) : (
            <AutoTextarea
              rows={2}
              value={(answers[q.index] as string) ?? ''}
              onChange={(e) => set(q.index, e.target.value)}
              placeholder="Your answer in a sentence or two"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
            />
          )}
        </div>
      ))}
      <button disabled={!done} onClick={() => onSubmit(answers)} className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:bg-slate-400">
        Submit answers
      </button>
    </div>
  )
}

const MARK_STYLE = {
  CORRECT: { icon: '✓', cls: 'border-emerald-200 bg-emerald-50', text: 'text-emerald-800' },
  PARTIAL: { icon: '½', cls: 'border-amber-200 bg-amber-50', text: 'text-amber-800' },
  WRONG: { icon: '✗', cls: 'border-rose-200 bg-rose-50', text: 'text-rose-800' },
}

function ResultView({ result, onRetry, onRevise, final }: { result: QuizResult; onRetry: () => void; onRevise?: (missed: string[]) => void; final?: boolean }) {
  const pct = Math.round(result.ratio * 100)
  const weak = result.ratio < 0.6
  return (
    <div className="space-y-4">
      <div className={`rounded-lg p-4 ${weak ? 'bg-amber-50' : 'bg-emerald-50'}`}>
        <p className={`text-lg font-semibold ${weak ? 'text-amber-900' : 'text-emerald-900'}`}>
          {result.score} / {result.total} ({pct}%)
        </p>
        {result.missed_concepts.length > 0 && <p className="text-sm text-slate-700">To revise: {result.missed_concepts.join(' · ')}</p>}
        <p className={`text-sm ${weak ? 'text-amber-800' : 'text-emerald-800'}`}>
          {final
            ? weak
              ? 'Below the 60% pass mark. Open the topics listed above to revise them, then take a new final test.'
              : 'Passed the final test. Well done.'
            : weak
              ? 'This topic is now marked as weak. Revise it, then try a new quiz.'
              : 'Good. This topic is marked as learned.'}
        </p>
        <div className="mt-3 flex gap-2">
          {onRevise && result.missed_concepts.length > 0 && (
            <button onClick={() => onRevise(result.missed_concepts)} className="rounded-lg bg-amber-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-amber-700">
              Revise what I missed ({result.missed_concepts.length} concept{result.missed_concepts.length > 1 ? 's' : ''})
            </button>
          )}
          <button onClick={onRetry} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 hover:border-indigo-400">
            {final ? 'New final test' : 'New quiz'}
          </button>
        </div>
      </div>
      {result.results.map((r) => {
        const st = MARK_STYLE[r.mark]
        return (
          <div key={r.index} className={`rounded-lg border p-4 ${st.cls}`}>
            {r.concept && <p className="mb-1 text-[11px] font-semibold tracking-wide text-slate-500 uppercase">{r.concept}</p>}
            <p className="font-medium">
              <span className={`mr-2 ${st.text}`}>{st.icon}</span>
              {r.index + 1}. {r.question}
            </p>
            <div className="selectable mt-2 space-y-1 text-sm">
              {r.type === 'mcq' ? (
                <p>
                  Your answer: {typeof r.given === 'number' && r.options ? r.options[r.given] : '–'}
                  {r.mark !== 'CORRECT' && <span className="block font-medium text-emerald-800">Correct: {r.correct_answer}</span>}
                </p>
              ) : (
                <>
                  <p>Your answer: {String(r.given ?? '')}</p>
                  {r.feedback && <p className={st.text}>{r.feedback}</p>}
                  <p className="text-slate-700">Model answer: {r.correct_answer}</p>
                </>
              )}
              <p className="text-slate-600">
                From the book: “{r.fact}”{' '}
                <a href={api.fileUrl(r.source.document_id, r.source.page_start)} target="_blank" rel="noreferrer" className="text-indigo-700 hover:underline">
                  {r.source.filename}, {pages(r.source)}
                </a>
              </p>
            </div>
          </div>
        )
      })}
    </div>
  )
}

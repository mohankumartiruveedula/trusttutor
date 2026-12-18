"""Learn mode: a quiz on what the lesson taught, checked against the source.

1. The LLM writes one question per concept of the topic's lesson plan (the same plan
   Teach me follows), from the topic's pages only. Each question carries a `fact`
   (one sentence stating the correct answer) and the source tag it came from.
2. The local NLI model checks every fact against its source passage. Questions whose answer
   the book does not back are thrown away before the student sees them.
3. Multiple-choice answers are marked exactly; short answers are marked by the LLM against
   the source passage and the model answer, with one line of feedback.
4. The score is saved per topic; topics under 60% show as weak in the topic map.
"""
from __future__ import annotations

import random
import re

from trusttutor.answer import prompts
from trusttutor.answer.verify import _all_windows, _norm
from trusttutor.config import settings
from trusttutor.learn.teach import lesson_plan
from trusttutor.learn.topics import find, parse_json, topic_map
from trusttutor.llm.base import LLMError, get_llm
from trusttutor.models import get_verifier
from trusttutor.store import db

QUIZ_SYSTEM = f"""You write quiz questions for a student, using ONLY the numbered sources.
You get a lesson plan: write exactly one question for each concept in it, in order, and
put the concept's name in "concept". Return JSON only, no prose, in this shape:
{{"questions": [
  {{"concept": "...", "type": "mcq", "question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0,
    "fact": "one full sentence stating the correct answer, as the source says it",
    "source": "S1", "explanation": "one sentence on why"}},
  {{"concept": "...", "type": "short", "question": "...", "answer": "a model answer in 1-2 sentences",
    "fact": "one full sentence stating the correct answer, as the source says it",
    "source": "S2", "explanation": "one sentence on why"}}
]}}
Rules:
1. Every question must be answerable from its one source passage alone.
2. Test understanding of ideas (what, why, how, compare), not page numbers, figure numbers,
   author names or citations.
3. Multiple-choice: exactly 4 options, one clearly correct, the others plausible but wrong.
   Use short-answer for "how" and "why" concepts, multiple-choice for definitions and facts.
4. If the sources hold too little to ask about, reply with exactly {prompts.NOT_FOUND}."""

GRADE_SYSTEM = """You mark a student's short answer using the source passage and a model answer.
Reply with one word on the first line: CORRECT, PARTIAL or WRONG.
Then one short, kind sentence of feedback that says what was missing or wrong, if anything.
Judge meaning, not wording. Do not use knowledge outside the source passage."""

_TAG = re.compile(r"S?(\d+)")


def make_quiz(collection_id: int, topic_key: str, n: int = 8, provider: str | None = None) -> dict:
    f = find(collection_id, topic_key)
    if f["topic"] is None:
        return _unit_quiz(collection_id, f, provider)
    plan = lesson_plan(collection_id, topic_key, provider)
    if not plan["concepts"]:
        raise ValueError("These pages hold too little to make a quiz from.")
    return _build(collection_id, topic_key, plan["topic"]["title"], plan["unit"]["title"],
                  plan["hits"], plan["concepts"][:n], provider)


def _unit_quiz(collection_id: int, f: dict, provider: str | None) -> dict:
    """Quiz on a whole unit: one concept from each topic, taken from that topic's lesson plan."""
    hits, concepts = [], []
    for t in f["unit"]["topics"][:8]:
        plan = lesson_plan(collection_id, t["key"], provider)
        if not plan["concepts"]:
            continue
        c = plan["concepts"][0]
        src = [plan["hits"][i - 1] for i in c["sources"] if 1 <= i <= len(plan["hits"])][:1]
        if not src:
            continue
        hits.append(src[0])
        concepts.append({**c, "name": f"{t['title']}: {c['name']}", "sources": [len(hits)]})
    if len(concepts) < 2:
        raise ValueError("This unit holds too little to make a quiz from.")
    return _build(collection_id, f["unit"]["key"], f["unit"]["title"], f["unit"]["title"], hits, concepts, provider)


FINAL_KEY = "final"
FINAL_TOPICS = 15  # questions in the final test: one concept from each of up to 15 topics


def final_status(collection_id: int) -> dict:
    """The final test unlocks once every topic in the map has a finished quiz (any score)."""
    scores = db.latest_scores(collection_id)
    topics = [(u["title"], t) for u in topic_map(collection_id) for t in u["topics"]]
    left = [t["title"] for _, t in topics if t["key"] not in scores]
    last = scores.get(FINAL_KEY)
    return {"unlocked": bool(topics) and not left, "done": len(topics) - len(left), "total": len(topics),
            "remaining": left[:5], "last": ({**last, "ratio": round(last["score"] / last["total"], 3)} if last else None)}


def make_final(collection_id: int, provider: str | None = None, seed: int | None = None) -> dict:
    """Final test over the whole knowledge base: weakest topics first, then a random mix;
    one concept per topic (a random one, so retakes differ), from that topic's lesson plan."""
    status = final_status(collection_id)
    if not status["unlocked"]:
        raise PermissionError(f"Finish a quiz in every topic first ({status['done']} of {status['total']} done).")
    rng = random.Random(seed)
    scores = db.latest_scores(collection_id)
    topics = [t for u in topic_map(collection_id) for t in u["topics"]]
    rng.shuffle(topics)
    topics.sort(key=lambda t: scores[t["key"]]["score"] / max(scores[t["key"]]["total"], 1))  # weakest first
    hits, concepts = [], []
    for t in topics:
        if len(concepts) >= FINAL_TOPICS:
            break
        plan = lesson_plan(collection_id, t["key"], provider)
        if not plan["concepts"]:
            continue
        c = rng.choice(plan["concepts"])
        src = [plan["hits"][i - 1] for i in c["sources"] if 1 <= i <= len(plan["hits"])][:1]
        if not src:
            continue
        hits.append(src[0])
        concepts.append({**c, "name": f"{t['title']}: {c['name']}", "sources": [len(hits)]})
    if len(concepts) < 2:
        raise ValueError("The material holds too little to make a final test from.")
    order = list(range(len(concepts)))  # questions in page order would give away the topic sequence
    rng.shuffle(order)
    hits = [hits[i] for i in order]
    concepts = [{**concepts[i], "sources": [k + 1]} for k, i in enumerate(order)]
    return _build(collection_id, FINAL_KEY, "Final test", "All units", hits, concepts, provider, max_tokens=7000)


def _build(collection_id: int, key: str, title: str, unit: str, hits: list[dict], concepts: list[dict],
           provider: str | None, max_tokens: int = 3000) -> dict:
    plan_text = "\n".join(f"{i}. {c['name']}: {c['summary']} (sources: {', '.join(f'S{s}' for s in c['sources'])})"
                          for i, c in enumerate(concepts, 1))
    prompt = (f"Sources:\n\n{prompts.format_sources(hits)}\n\nTopic: {title} (unit: {unit}).\n\n"
              f"Lesson plan:\n{plan_text}")
    # A fresh quiz every time: no cache, a little randomness.
    out = get_llm(provider).generate(QUIZ_SYSTEM, prompt, temperature=0.7, max_tokens=max_tokens, use_cache=False)
    try:
        raw = parse_json(out.text).get("questions", [])
    except ValueError as e:
        if str(e) == "NOT_FOUND":
            raise ValueError("These pages hold too little to make a quiz from.") from e
        raise ValueError("The model did not return a valid quiz. Try again.") from e

    candidates = [q for q in (_clean(q, len(hits)) for q in raw) if q]
    checked = _check_against_source(candidates, hits)
    questions = [q for q in checked if q["verified"]]
    dropped = len(checked) - len(questions)
    if len(questions) < 2:
        raise ValueError("Could not make enough questions that the material backs. Try again.")
    for q in questions:
        c = hits[q["source_index"]]["chunk"]
        q["source_ref"] = {"chunk_id": c["id"], "document_id": c["document_id"], "filename": c["filename"],
                           "page_start": c["page_start"], "page_end": c["page_end"]}
    quiz_id = db.save_quiz(collection_id, key, title, questions)
    return {
        "quiz_id": quiz_id, "topic_key": key, "title": title, "chapter": unit,
        "concepts": [c["name"] for c in concepts], "dropped_unverified": dropped,
        "provider": out.provider, "model": out.model,
        "questions": [_public(i, q) for i, q in enumerate(questions)],
    }


def _clean(q: dict, n_sources: int) -> dict | None:
    """Validate one generated question; None if malformed."""
    if not isinstance(q, dict):
        return None
    kind = str(q.get("type", "")).lower()
    question, fact = str(q.get("question", "")).strip(), str(q.get("fact", "")).strip()
    m = _TAG.search(str(q.get("source", "")))
    if not question or not fact or not m or not (1 <= int(m.group(1)) <= n_sources):
        return None
    base = {"type": kind, "concept": str(q.get("concept", "")).strip()[:120], "question": question, "fact": fact, "source_index": int(m.group(1)) - 1,
            "explanation": str(q.get("explanation", "")).strip()}
    if kind == "mcq":
        opts = [str(o).strip() for o in q.get("options", []) if str(o).strip()]
        idx = q.get("answer_index")
        if len(opts) != 4 or not isinstance(idx, int) or not 0 <= idx < 4 or len(set(opts)) != 4:
            return None
        # shuffle so the right answer is not always in the same place
        order = list(range(4))
        random.shuffle(order)
        return {**base, "options": [opts[i] for i in order], "answer_index": order.index(idx)}
    if kind == "short":
        answer = str(q.get("answer", "")).strip()
        return {**base, "answer": answer or fact} if answer or fact else None
    return None


def _check_against_source(questions: list[dict], hits: list[dict]) -> list[dict]:
    """Keep a question only if its stated answer (fact) is entailed by its source passage."""
    pairs, owner = [], []
    for qi, q in enumerate(questions):
        for w in _all_windows(hits[q["source_index"]]["chunk"]["text"]):
            pairs.append((w, _norm(q["fact"])))
            owner.append(qi)
    scores = get_verifier().entailment(pairs) if pairs else []
    best = [0.0] * len(questions)
    for qi, s in zip(owner, scores):
        best[qi] = max(best[qi], float(s))
    return [{**q, "verify_score": round(best[i], 3), "verified": best[i] >= settings.verify_threshold}
            for i, q in enumerate(questions)]


def _public(i: int, q: dict) -> dict:
    """What the student sees before answering (no answers)."""
    out = {"index": i, "type": q["type"], "concept": q.get("concept", ""), "question": q["question"]}
    if q["type"] == "mcq":
        out["options"] = q["options"]
    return out


def grade(quiz_id: int, answers: list, provider: str | None = None) -> dict:
    quiz = db.get_quiz(quiz_id)
    if not quiz:
        raise KeyError("Quiz not found")
    results, score = [], 0.0
    for i, q in enumerate(quiz["questions"]):
        given = answers[i] if i < len(answers) else None
        ref = q["source_ref"]
        r = {"index": i, "type": q["type"], "concept": q.get("concept", ""), "question": q["question"], "given": given,
             "explanation": q["explanation"], "fact": q["fact"], "source": ref}
        if q["type"] == "mcq":
            ok = isinstance(given, int) and given == q["answer_index"]
            r.update(mark="CORRECT" if ok else "WRONG", correct_index=q["answer_index"],
                     options=q["options"], correct_answer=q["options"][q["answer_index"]], feedback="")
        else:
            r.update(correct_answer=q["answer"], **_grade_short(q, str(given or ""), provider))
        score += {"CORRECT": 1.0, "PARTIAL": 0.5}.get(r["mark"], 0.0)
        results.append(r)
    total = len(quiz["questions"])
    db.save_attempt(quiz, score, total, [{"index": r["index"], "mark": r["mark"]} for r in results])
    missed = list(dict.fromkeys(r["concept"] for r in results if r["mark"] != "CORRECT" and r["concept"]))
    return {"quiz_id": quiz_id, "topic_key": quiz["topic_key"], "title": quiz["topic_title"],
            "missed_concepts": missed, "score": score, "total": total, "ratio": score / total if total else 0.0, "results": results}


def _grade_short(q: dict, given: str, provider: str | None) -> dict:
    if len(given.strip()) < 2:
        return {"mark": "WRONG", "feedback": "No answer given."}
    source = (db.chunks_by_ids([q["source_ref"]["chunk_id"]]).get(q["source_ref"]["chunk_id"]) or {}).get("text", "")
    prompt = (f"Source passage:\n{source}\n\nQuestion: {q['question']}\n\nModel answer: {q['answer']}\n\n"
              f"Student answer: {given}")
    try:
        text = get_llm(provider).generate(GRADE_SYSTEM, prompt, temperature=0.0, max_tokens=200).text.strip()
    except LLMError:
        # offline fallback: does the student's answer imply the fact?
        s = get_verifier().entailment([(_norm(given), _norm(q["fact"]))])[0]
        return {"mark": "CORRECT" if s >= settings.verify_threshold else "WRONG",
                "feedback": "Marked offline by the claim checker."}
    m = re.search(r"\b(CORRECT|PARTIAL|WRONG)\b", text.upper())
    lines = [ln for ln in text.splitlines() if ln.strip()]
    feedback = " ".join(lines[1:]) if len(lines) > 1 else re.sub(r"^\W*(CORRECT|PARTIAL|WRONG)\W*", "", lines[0] if lines else "", flags=re.I)
    return {"mark": m.group(1) if m else "WRONG", "feedback": feedback.strip()[:300]}

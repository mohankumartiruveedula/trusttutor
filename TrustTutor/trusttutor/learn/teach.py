"""Learn mode: a lesson plan per topic, then a lesson that teaches every concept in it.

1. Lesson plan: the LLM lists the concepts on the topic's pages, in page order, each with
   the source passages it comes from (cached, so the plan is the same every time).
2. Lesson: one section per concept (explanation, how it works, the material's own example),
   then a recap. The quiz is written from the same plan, so it only asks what was taught.

Same trust rules as Exam Prep: only the topic's pages, citations on every fact, and the
gate 3 claim check (unbacked sentences are removed).
"""
from __future__ import annotations

import re
import time

from trusttutor.answer import prompts
from trusttutor.answer.pipeline import REFUSAL_TEXT, _evidence, apply_gate3, extract_citations, is_not_found
from trusttutor.answer.verify import verify_answer
from trusttutor.learn.topics import find, parse_json
from trusttutor.llm.base import LLMError, get_llm

MAX_CHUNKS = 30  # topics are a few pages (~2 chunks a page); cap ~12k tokens. Coverage is reported.
MAX_CONCEPTS = 10

PLAN_SYSTEM = f"""You plan a lesson from the numbered sources, which are the pages of one topic in a
student's study material. List every concept a student must learn from these pages, in the order
the pages present them: definitions, how something works, algorithms and their steps, worked
examples worth knowing, comparisons, advantages and limitations.

Return JSON only:
{{"concepts": [{{"name": "short name", "summary": "one sentence, as the source says it", "sources": ["S1", "S2"]}}]}}

Rules: 3 to 10 concepts; cover every idea the pages teach (merge small related ones rather than
drop any); use only the sources; skip exercises, references and page furniture.
If the sources teach nothing, reply with exactly {prompts.NOT_FOUND}."""

TEACH_SYSTEM = f"""You are TrustTutor in Learn mode, teaching a topic to a student who is new to it.
You use ONLY the numbered sources, which are the pages of this topic in the student's material,
and you follow the lesson plan you are given.

Write the lesson in this shape:
## Overview
Two or three sentences: what this topic is and why it matters.
## 1. <first concept name from the plan>
Explain it simply, then how it works step by step. If the sources give an example, code, numbers
or a figure description for it, walk through that example. 80 to 200 words.
## 2. <next concept> ... (one section for EVERY concept in the plan, in order, none skipped)
## Recap
One short bullet per concept.

Rules:
1. Use only facts stated in the sources. No outside knowledge, no invented examples.
2. End every sentence that states a fact with its source tag, like [S1] or [S2][S3].
3. Keep each sentence to one fact, in plain words a first-year student understands.
4. If the sources do not explain this topic at all, reply with exactly {prompts.NOT_FOUND}."""

_TAG = re.compile(r"S?(\d+)")


def _hits(chunks: list[dict]) -> list[dict]:
    return [{"chunk": c} for c in chunks[:MAX_CHUNKS]]


def _coverage(chunks: list[dict], hits: list[dict]) -> dict:
    """How much of the topic the lesson read: all of it unless the topic is very long."""
    read = [h["chunk"] for h in hits]
    return {"chunks_read": len(read), "chunks_total": len(chunks),
            "last_page_read": max((c.get("page_end") or c["page_start"] for c in read), default=None),
            "complete": len(read) >= len(chunks)}


def lesson_plan(collection_id: int, topic_key: str, provider: str | None = None) -> dict:
    """{"unit", "topic", "hits", "concepts": [{"name", "summary", "sources": [1, 2]}]}"""
    f = find(collection_id, topic_key)
    if f["topic"] is None:
        raise KeyError("Pick a topic inside the unit to learn it.")
    hits = _hits(f["chunks"])
    prompt = (f"Sources:\n\n{prompts.format_sources(hits)}\n\n"
              f"Topic: {f['topic']['title']} (unit: {f['unit']['title']}). Plan the lesson.")
    text = get_llm(provider).generate(PLAN_SYSTEM, prompt, temperature=0.0, max_tokens=1500).text
    concepts = []
    try:
        for c in parse_json(text).get("concepts", []):
            name = str(c.get("name", "")).strip()
            src = [int(m.group(1)) for s in c.get("sources", []) for m in [_TAG.search(str(s))] if m]
            src = [s for s in src if 1 <= s <= len(hits)]
            if name:
                concepts.append({"name": name[:100], "summary": str(c.get("summary", "")).strip()[:300],
                                 "sources": src or [1]})
    except ValueError:
        pass  # NOT_FOUND or bad JSON: no plan
    return {"unit": f["unit"], "topic": f["topic"], "hits": hits, "concepts": concepts[:MAX_CONCEPTS],
            "coverage": _coverage(f["chunks"], hits)}


def teach(collection_id: int, topic_key: str, provider: str | None = None, revise: bool = False,
          focus: list[str] | None = None) -> dict:
    t0 = time.perf_counter()
    plan = lesson_plan(collection_id, topic_key, provider)
    hits, concepts = plan["hits"], plan["concepts"]
    if focus:  # revise only the concepts the student missed
        picked = [c for c in concepts if c["name"] in set(focus)]
        concepts = picked or concepts
    result: dict = {
        "topic_key": topic_key, "chapter": plan["unit"]["title"], "title": plan["topic"]["title"],
        "pages": plan["topic"]["pages"], "coverage": plan["coverage"], "concepts": [{k: c[k] for k in ("name", "summary")} for c in concepts],
        "verdict": "answered", "refusal_gate": None, "refusal_reason": None, "answer": "", "citations": [],
        "evidence": _evidence(hits, []), "verification": None, "draft_answer": None,
        "removed_claims": [], "provider": None, "model": None, "cached": False,
    }
    if not concepts:
        result.update(verdict="refused", refusal_gate="llm_not_found", answer=REFUSAL_TEXT,
                      refusal_reason="These pages do not hold enough to teach from.")
        return _done(result, t0)
    plan_text = "\n".join(f"{i}. {c['name']}: {c['summary']} (sources: {', '.join(f'S{s}' for s in c['sources'])})"
                          for i, c in enumerate(concepts, 1))
    ask = f"Topic: {plan['topic']['title']} (unit: {plan['unit']['title']}).\n\nLesson plan:\n{plan_text}"
    if revise:
        ask += ("\n\nThe student scored low on a quiz about this. Go slower, use the simplest words, "
                "walk through the example in more steps, and point out the detail students usually miss.")
    prompt = f"Sources:\n\n{prompts.format_sources(hits)}\n\n{ask}"
    try:
        out = get_llm(provider).generate(TEACH_SYSTEM, prompt, max_tokens=6000)
    except LLMError as e:
        result.update(verdict="error", refusal_reason=str(e))
        return _done(result, t0)
    result.update(provider=out.provider, model=out.model, cached=out.cached)
    text = out.text.strip()
    if is_not_found(text):
        result.update(verdict="refused", refusal_gate="llm_not_found", answer=REFUSAL_TEXT,
                      refusal_reason="These pages do not explain the topic well enough to teach it.")
        return _done(result, t0)
    cited = extract_citations(text, len(hits))
    if not cited:
        result.update(verdict="refused", refusal_gate="no_citations", answer=REFUSAL_TEXT,
                      refusal_reason="The lesson did not cite the material, so it cannot be trusted.")
        return _done(result, t0)
    result["evidence"] = _evidence(hits, cited)
    result["citations"] = [e for e in result["evidence"] if e["cited"]]
    v = verify_answer(text, hits)
    result["verification"] = v
    apply_gate3(result, text, hits, v)
    # which planned concepts got a section in the final lesson
    final = result["answer"].lower()
    for c in result["concepts"]:
        c["covered"] = c["name"].lower() in final
    return _done(result, t0)


def _done(result: dict, t0: float) -> dict:
    result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    return result

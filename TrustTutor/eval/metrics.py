"""Automatic metrics for the A / B / C comparison.

grounded_in_book: what share of an answer's claims the textbook supports. Every
mode is checked the same way, against the same passages (the best-ranked chunks
of the whole collection for that question), with the same NLI model as Gate 3.
So the LLM-only answer is judged by the same rule as the RAG answers, even
though it never saw the book.

judge_answer: an LLM marks an answer CORRECT / PARTIAL / WRONG against the gold
answer written from the book. Marks can be overridden by hand in the CSV.
"""
from __future__ import annotations

import re

from trusttutor.answer.verify import _all_windows, _norm, split_claims
from trusttutor.config import settings
from trusttutor.llm.base import get_llm
from trusttutor.models import get_verifier
from trusttutor.retrieve.search import retrieve


def book_passages(collection_id: int, question: str, top_n: int = 8) -> list[str]:
    res = retrieve(collection_id, question, hybrid=True, use_rerank=True, top_n=top_n)
    return [h["chunk"]["text"] for h in res["hits"]]


def grounded_in_book(answer: str, passages: list[str]) -> dict:
    """Returns {"checked", "supported", "ratio"} (ratio None when nothing to check)."""
    claims = [c for c in split_claims(answer) if not c["meta"]]
    windows = [w for p in passages for w in _all_windows(p)]
    if not claims or not windows:
        return {"checked": len(claims), "supported": 0, "ratio": None}
    pairs = [(w, _norm(c["text"])) for c in claims for w in windows]
    scores = get_verifier().entailment(pairs)
    n = len(windows)
    supported = sum(max(scores[i * n:(i + 1) * n]) >= settings.verify_threshold for i in range(len(claims)))
    return {"checked": len(claims), "supported": supported, "ratio": supported / len(claims)}


JUDGE_SYSTEM = """You grade a student's answer to an exam question against a reference answer
taken from the textbook. Reply with one word on the first line:
CORRECT  - the key points of the reference are present and nothing important is wrong
PARTIAL  - some key points are present, but some are missing or slightly wrong
WRONG    - the main point is missing or wrong
Then one short sentence of reason."""


def judge_answer(question: str, gold: str, answer: str, provider: str | None = None) -> tuple[str, str]:
    prompt = f"Question: {question}\n\nReference answer:\n{gold}\n\nStudent answer:\n{answer}"
    text = get_llm(provider).generate(JUDGE_SYSTEM, prompt, temperature=0.0, max_tokens=300).text
    m = re.search(r"\b(CORRECT|PARTIAL|WRONG)\b", text.upper())
    return (m.group(1) if m else "UNKNOWN"), text.strip().splitlines()[-1][:200]


SCORE = {"CORRECT": 1.0, "PARTIAL": 0.5, "WRONG": 0.0}

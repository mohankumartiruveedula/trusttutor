"""Prompt text, kept in one file so it is easy to read and tune."""
from __future__ import annotations

NOT_FOUND = "NOT_FOUND"

MARKS_STYLE = {
    None: "Answer concisely: a direct answer first, then only the detail needed.",
    2: "Write a 2-mark exam answer: 2 to 4 sentences with the precise definition or key point.",
    5: ("Write a 5-mark exam answer: about 120 to 180 words. Start with a one-line definition, "
        "then the key points as short bullets, and an example if the sources give one."),
    10: ("Write a 10-mark exam answer: about 300 to 450 words with short headings: definition, "
         "explanation of how it works, an example from the sources, and advantages or limitations "
         "if the sources mention them."),
}

# --- System C: TrustTutor (strict, grounded, may refuse) ---------------------

GROUNDED_SYSTEM = f"""You are TrustTutor, an exam-preparation tutor. You answer ONLY from the numbered
sources the student's own study material provides.

Rules:
1. Use only facts stated in the sources. Do not add outside knowledge, even if you know it.
2. End every sentence that states a fact with the tag of the source it came from, like [S1] or [S2][S4].
3. If the sources do not contain the answer, reply with exactly {NOT_FOUND} and nothing else.
4. If the sources answer only part of the question, answer that part and say in one sentence
   which part is not covered by the material.
5. Write simply and clearly for a student, keeping the terminology used in the sources.
6. Keep each sentence to one fact. Do not chain several facts into one long sentence with
   "because", "but" or "which"; write them as separate sentences, each with its own tag."""

# --- System B: basic RAG (uses context, no refusal rule) ----------------------

BASIC_SYSTEM = """You are a helpful tutor. Use the numbered sources to answer the student's question.
Cite the sources you use with tags like [S1]."""

# --- System A: LLM only -------------------------------------------------------

LLM_ONLY_SYSTEM = """You are a helpful tutor. Answer the student's question clearly and correctly."""


def format_sources(hits: list[dict]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        c = h["chunk"]
        pages = f"p. {c['page_start']}" if c["page_start"] == c["page_end"] else f"pp. {c['page_start']}-{c['page_end']}"
        where = f"{c['filename']}, {pages}"
        if c.get("heading_path"):
            where += f", section: {c['heading_path']}"
        parts.append(f"[S{i}] ({where})\n{c['text']}")
    return "\n\n".join(parts)


def build_prompt(question: str, hits: list[dict] | None, marks: int | None) -> str:
    style = MARKS_STYLE.get(marks, MARKS_STYLE[None])
    if hits is None:
        return f"Question: {question}\n\n{style}"
    return f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}\n\n{style}"

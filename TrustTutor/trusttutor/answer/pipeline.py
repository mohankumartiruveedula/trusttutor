"""The answer pipeline, with switches so one function runs all three systems.

    mode="llm_only"    System A: no retrieval, the LLM answers from its own knowledge
    mode="basic"       System B: vector top-5 -> LLM with sources, no refusal rules
    mode="trusttutor"  System C: hybrid search -> re-rank -> gate 1 -> strict prompt -> gate 2

Refusal gates (System C):
    gate 1 "low_retrieval_score":  best re-ranker score < REFUSE_THRESHOLD -> refuse before calling the LLM
    gate 2 "llm_not_found":        the LLM replied NOT_FOUND
    gate 2 "no_citations":         the LLM answered without citing any source -> treated as unsupported
    gate 3 "claims_unsupported":   a local NLI model checks every claim against its cited source;
                                   if fewer than VERIFY_MIN_SUPPORTED of them are supported -> refuse,
                                   otherwise unsupported claims are flagged in the answer
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass

from trusttutor.answer import prompts
from trusttutor.answer.verify import remove_claims, verify_answer
from trusttutor.config import settings
from trusttutor.llm.base import LLMError, get_llm
from trusttutor.retrieve.expand import expand_abbreviations, rewrite_query
from trusttutor.retrieve.search import retrieve
from trusttutor.store import db

MODES = ("llm_only", "basic", "trusttutor")
REFUSAL_TEXT = "Not found in your study material."


@dataclass
class Options:
    retrieve: bool = True
    hybrid: bool = True
    rerank: bool = True
    refuse: bool = True
    strict_prompt: bool = True
    verify: bool = True
    expand: bool = True  # abbreviation expansion + LLM rewrite before gate 1 (TrustTutor only)
    k: int | None = None
    top_n: int | None = None

    @classmethod
    def for_mode(cls, mode: str) -> "Options":
        if mode == "llm_only":
            return cls(retrieve=False, hybrid=False, rerank=False, refuse=False, strict_prompt=False, verify=False, expand=False)
        if mode == "basic":
            return cls(retrieve=True, hybrid=False, rerank=False, refuse=False, strict_prompt=False, verify=False, expand=False)
        if mode == "trusttutor":
            return cls()
        raise ValueError(f"Unknown mode '{mode}'. Use one of {MODES}.")


_TAG = re.compile(r"\[S(\d+)\]")


def extract_citations(text: str, n_sources: int) -> list[int]:
    """Source numbers (1-based) cited in the answer, in order of first use, invalid ones dropped."""
    seen: list[int] = []
    for m in _TAG.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    # Also accept grouped tags like [S1, S3] or [S1][S2]
    for grp in re.findall(r"\[S\d+(?:\s*,\s*S?\d+)+\]", text):
        for num in re.findall(r"\d+", grp):
            n = int(num)
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


def is_not_found(text: str) -> bool:
    t = text.strip().strip("`*_. \"'").upper()
    return t == prompts.NOT_FOUND or t.startswith(prompts.NOT_FOUND) and len(t) < 40


def _evidence(hits: list[dict], cited: list[int]) -> list[dict]:
    out = []
    for i, h in enumerate(hits, start=1):
        c = h["chunk"]
        out.append({
            "tag": f"S{i}",
            "chunk_id": c["id"],
            "document_id": c["document_id"],
            "filename": c["filename"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "heading_path": c.get("heading_path", ""),
            "text": c["text"],
            "vector_score": h.get("vector_score"),
            "vector_rank": h.get("vector_rank"),
            "bm25_score": h.get("bm25_score"),
            "bm25_rank": h.get("bm25_rank"),
            "rrf_score": h.get("rrf_score"),
            "rerank_score": h.get("rerank_score"),
            "cited": i in cited,
        })
    return out


def answer_question(collection_id: int | None, question: str, mode: str = "trusttutor",
                    marks: int | None = None, provider: str | None = None,
                    options: Options | None = None, log: bool = True, use_cache: bool = True) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty.")
    if marks not in (None, 2, 5, 10):
        raise ValueError("marks must be 2, 5, 10 or empty")
    opts = options or Options.for_mode(mode)
    t0 = time.perf_counter()
    result: dict = {
        "question": question, "mode": mode, "marks": marks, "collection_id": collection_id,
        "options": asdict(opts), "verdict": "answered", "refusal_gate": None, "refusal_reason": None,
        "answer": "", "citations": [], "evidence": [], "top_score": None, "score_kind": None,
        "threshold": None, "verification": None, "draft_answer": None, "removed_claims": [], "search_query": None, "provider": None, "model": None, "cached": False, "timings": {},
    }

    hits: list[dict] | None = None
    llm_question = question
    if opts.retrieve:
        if collection_id is None:
            raise ValueError("A collection is required for this mode.")
        query = expand_abbreviations(collection_id, question) if opts.expand else question
        llm_question = query  # the answering model sees the spelled-out form too
        r = retrieve(collection_id, query, hybrid=opts.hybrid, use_rerank=opts.rerank,
                     k=opts.k, top_n=opts.top_n)
        threshold = settings.refuse_threshold if r["score_kind"] == "rerank" else settings.refuse_threshold_vector
        if opts.expand and r["hits"] and r["top_score"] < threshold:
            # weak match: let the LLM phrase it like the textbook would, keep the better search
            rewritten = rewrite_query(question, provider)
            if rewritten and rewritten.lower() != query.lower():
                r2 = retrieve(collection_id, rewritten, hybrid=opts.hybrid, use_rerank=opts.rerank,
                              k=opts.k, top_n=opts.top_n)
                if r2["top_score"] > r["top_score"]:
                    r, query = r2, rewritten
                    llm_question = f"{question}\n(In the material's terms: {rewritten})"
        result["search_query"] = query if query != question else None
        hits = r["hits"]
        result["timings"]["retrieve_ms"] = int((time.perf_counter() - t0) * 1000)
        result["top_score"] = r["top_score"]
        result["score_kind"] = r["score_kind"]
        result["evidence"] = _evidence(hits, [])
        result["threshold"] = threshold

        # ---- Gate 1: weak retrieval -> refuse without asking the LLM
        if opts.refuse and (not hits or r["top_score"] < threshold):
            result.update(
                verdict="refused", refusal_gate="low_retrieval_score",
                answer=REFUSAL_TEXT,
                refusal_reason=(
                    "No part of the material matched the question well enough "
                    f"(best match {r['top_score']:.2f}, needs {threshold:.2f})." if hits else
                    "This collection has no indexed material yet."
                ),
            )
            return _finish(result, t0, log)

    system = (prompts.GROUNDED_SYSTEM if opts.strict_prompt else
              prompts.BASIC_SYSTEM if hits is not None else prompts.LLM_ONLY_SYSTEM)
    prompt = prompts.build_prompt(llm_question, hits, marks)
    t1 = time.perf_counter()
    try:
        llm = get_llm(provider)
        out = llm.generate(system, prompt, max_tokens=1500 if marks == 10 else None, use_cache=use_cache)
    except LLMError as e:
        result.update(verdict="error", answer="", refusal_reason=str(e))
        return _finish(result, t0, log)
    result["timings"]["generate_ms"] = int((time.perf_counter() - t1) * 1000)
    result.update(provider=out.provider, model=out.model, cached=out.cached)
    text = out.text.strip()

    if hits is None:  # System A: nothing to cite
        result["answer"] = text
        return _finish(result, t0, log)

    # ---- Gate 2: the LLM itself says the sources do not answer
    if opts.refuse and is_not_found(text):
        result.update(verdict="refused", refusal_gate="llm_not_found", answer=REFUSAL_TEXT,
                      refusal_reason="The retrieved passages do not contain the answer.")
        return _finish(result, t0, log)

    cited = extract_citations(text, len(hits))
    if opts.refuse and not cited:
        result.update(verdict="refused", refusal_gate="no_citations", answer=REFUSAL_TEXT,
                      refusal_reason="The model's answer did not cite the material, so it cannot be trusted.")
        return _finish(result, t0, log)

    result["evidence"] = _evidence(hits, cited)
    result["citations"] = [e for e in result["evidence"] if e["cited"]]

    # ---- Gate 3: check every claim against the source it cites
    if opts.verify:
        t2 = time.perf_counter()
        v = verify_answer(text, hits)
        result["timings"]["verify_ms"] = int((time.perf_counter() - t2) * 1000)
        result["verification"] = v
        if opts.refuse and not apply_gate3(result, text, hits, v):
            return _finish(result, t0, log)
        text = result["answer"] or text

    result["answer"] = text
    return _finish(result, t0, log)


def apply_gate3(result: dict, text: str, hits: list[dict], v: dict) -> bool:
    """Apply the gate 3 policy to a verified answer, updating `result` in place.

    Returns False when the answer is refused. With the trim policy, unbacked sentences are
    removed and result["answer"] holds the trimmed text; otherwise result["answer"] = text."""
    result["answer"] = text
    bad = [c for c in v["claims"] if c["status"] in ("unsupported", "no_citation")]
    if not (v["checked"] and bad):
        return True
    trim = settings.verify_policy == "trim"
    need = settings.verify_trim_min if trim else settings.verify_min_supported
    trimmed = remove_claims(text, [c["raw"] for c in bad]) if trim else ""
    if v["ratio"] < need or (trim and not extract_citations(trimmed, len(hits))):
        result.update(
            verdict="refused", refusal_gate="claims_unsupported", answer=REFUSAL_TEXT, draft_answer=text,
            refusal_reason=(f"Only {v['supported']} of {v['checked']} claims in the draft answer are backed by "
                            f"the passages they cite (needs {need:.0%})."),
        )
        return False
    if trim:
        # Keep what the book backs, drop the rest, and show the student what was removed.
        result.update(draft_answer=text, removed_claims=[c["text"] for c in bad], answer=trimmed)
        cited = extract_citations(trimmed, len(hits))
        result["evidence"] = _evidence(hits, cited)
        result["citations"] = [e for e in result["evidence"] if e["cited"]]
    return True


def _finish(result: dict, t0: float, log: bool) -> dict:
    result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    if log:
        result["log_id"] = db.log_answer({
            **result,
            "citations": [{k: e[k] for k in ("tag", "chunk_id", "filename", "page_start", "page_end")}
                          for e in result["citations"]],
            "evidence": [{k: v for k, v in e.items() if k != "text"} for e in result["evidence"]]
            + ([{"verification": result["verification"]}] if result.get("verification") else []),
        })
    return result

"""Retrieval: vector search, BM25 keyword search, fusion and re-ranking.

    vector_search  -> FAISS cosine similarity on bge embeddings (meaning)
    bm25_search    -> BM25 on word tokens (exact terms such as "2NF", "LRU")
    rrf_fuse       -> Reciprocal Rank Fusion: score = sum 1 / (k + rank)
    rerank         -> cross-encoder reads (question, chunk) together, 0..1 score

Each hit is a dict carrying the chunk plus every score it got along the way,
so the evidence panel can show why a chunk was chosen.
"""
from __future__ import annotations

import re
import unicodedata
import threading

from trusttutor.config import settings
from trusttutor.ingest.indexer import embed_query, load_index
from trusttutor.models import get_reranker
from trusttutor.store import db

_cache_lock = threading.Lock()
_vector_cache: dict[int, tuple[int, object, list[int]]] = {}  # cid -> (version, faiss index, ids)
_bm25_cache: dict[int, tuple[int, object, list[int]]] = {}    # cid -> (version, BM25Okapi, ids)

_STOP = set("""a an the of to in on for and or is are was were be been being by with as at from that this
these those it its into than then so such what which who whom how why when where do does did can could
should would will shall may might must not no yes if else explain define describe give list write short
note notes about between""".split())


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()  # "ﬁrst" -> "first"
    return [t for t in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text) if t not in _STOP]


def _version(collection_id: int) -> int:
    c = db.get_collection(collection_id)
    return c["index_version"] if c else -1


def _get_vector_index(collection_id: int):
    v = _version(collection_id)
    with _cache_lock:
        cached = _vector_cache.get(collection_id)
        if cached and cached[0] == v:
            return cached[1], cached[2]
    index, ids = load_index(collection_id)
    with _cache_lock:
        _vector_cache[collection_id] = (v, index, ids)
    return index, ids


def _get_bm25(collection_id: int):
    from rank_bm25 import BM25Okapi

    v = _version(collection_id)
    with _cache_lock:
        cached = _bm25_cache.get(collection_id)
        if cached and cached[0] == v:
            return cached[1], cached[2]
    chunks = db.collection_chunks(collection_id)
    if not chunks:
        bm25, ids = None, []
    else:
        corpus = [tokenize(f"{c.get('heading_path', '')} {c['text']}") or ["_"] for c in chunks]
        bm25, ids = BM25Okapi(corpus), [c["id"] for c in chunks]
    with _cache_lock:
        _bm25_cache[collection_id] = (v, bm25, ids)
    return bm25, ids


def vector_search(collection_id: int, query: str, k: int) -> list[dict]:
    index, ids = _get_vector_index(collection_id)
    if index is None or not ids:
        return []
    qv = embed_query(query).reshape(1, -1).astype("float32")
    scores, idxs = index.search(qv, min(k, len(ids)))
    out = []
    for rank, (s, i) in enumerate(zip(scores[0], idxs[0]), start=1):
        if i < 0:
            continue
        out.append({"chunk_id": ids[i], "vector_score": float(s), "vector_rank": rank})
    return out


def bm25_search(collection_id: int, query: str, k: int) -> list[dict]:
    bm25, ids = _get_bm25(collection_id)
    q = tokenize(query)
    if bm25 is None or not q:
        return []
    scores = bm25.get_scores(q)
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {"chunk_id": ids[i], "bm25_score": float(scores[i]), "bm25_rank": r}
        for r, i in enumerate(order, start=1) if scores[i] > 0
    ]


def rrf_fuse(lists: list[list[dict]], k: int | None = None, limit: int | None = None) -> list[dict]:
    """Merge ranked lists. A chunk ranked high in either list ends up high."""
    k = settings.rrf_k if k is None else k
    merged: dict[int, dict] = {}
    for hits in lists:
        for rank, h in enumerate(hits, start=1):
            m = merged.setdefault(h["chunk_id"], {"chunk_id": h["chunk_id"], "rrf_score": 0.0})
            m["rrf_score"] += 1.0 / (k + rank)
            for key, val in h.items():
                if key != "chunk_id":
                    m[key] = val
    out = sorted(merged.values(), key=lambda h: h["rrf_score"], reverse=True)
    return out[:limit] if limit else out


def attach_chunks(hits: list[dict]) -> list[dict]:
    data = db.chunks_by_ids([h["chunk_id"] for h in hits])
    out = []
    for h in hits:
        c = data.get(h["chunk_id"])
        if c:
            out.append({**h, "chunk": c})
    return out


def rerank(query: str, hits: list[dict], top_n: int) -> list[dict]:
    if not hits:
        return []
    passages = [f"{h['chunk'].get('heading_path', '')}\n{h['chunk']['text']}".strip() for h in hits]
    scores = get_reranker().score(query, passages)
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_n]


def retrieve(collection_id: int, query: str, *, hybrid: bool = True, use_rerank: bool = True,
             k: int | None = None, top_n: int | None = None) -> dict:
    """Run the retrieval part of the pipeline.

    Returns {"hits": final top_n hits with chunks, "candidates": number considered,
             "top_score": score the refusal gate looks at, "score_kind": which score that is}
    """
    k = k or settings.retrieve_k
    top_n = top_n or settings.final_k
    vec = vector_search(collection_id, query, k)
    if hybrid:
        kw = bm25_search(collection_id, query, k)
        candidates = rrf_fuse([vec, kw], limit=k)
    else:
        candidates = vec
    candidates = attach_chunks(candidates)
    if use_rerank:
        hits = rerank(query, candidates, top_n)
        top = hits[0]["rerank_score"] if hits else 0.0
        kind = "rerank"
    else:
        hits = candidates[:top_n]
        top = max((h.get("vector_score", 0.0) for h in hits), default=0.0)
        kind = "vector"
    return {"hits": hits, "candidates": len(candidates), "top_score": top, "score_kind": kind}

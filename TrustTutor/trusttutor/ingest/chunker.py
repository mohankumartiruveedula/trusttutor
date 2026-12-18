"""Split text blocks into chunks that follow the document's headings.

Rules:
  * a new heading always starts a new chunk, so a chunk never mixes two sections;
  * a chunk grows paragraph by paragraph up to about CHUNK_TOKENS tokens;
  * the next chunk repeats the last ~CHUNK_OVERLAP_TOKENS tokens, so a fact
    split across a boundary still appears whole in one chunk;
  * every chunk keeps page_start, page_end and its heading path, e.g.
    "Unit 3 > Normalization > 2NF", which is what citations show.
"""
from __future__ import annotations

import re

from trusttutor.config import settings


def count_tokens(text: str) -> int:
    """Cheap token estimate (~1.3 tokens per word); good enough for sizing."""
    return int(len(text.split()) * 1.3) + 1


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Split one very long paragraph on sentence boundaries."""
    if count_tokens(text) <= max_tokens:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], []
    for s in sentences:
        if cur and count_tokens(" ".join(cur + [s])) > max_tokens:
            out.append(" ".join(cur))
            cur = []
        if count_tokens(s) > max_tokens:  # a single huge "sentence": hard split by words
            words = s.split()
            step = max(1, int(max_tokens / 1.3))
            out.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
            continue
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_blocks(blocks: list[dict], chunk_tokens: int | None = None,
                 overlap_tokens: int | None = None) -> list[dict]:
    chunk_tokens = chunk_tokens or settings.chunk_tokens
    overlap_tokens = settings.chunk_overlap_tokens if overlap_tokens is None else overlap_tokens

    chunks: list[dict] = []
    path: list[tuple[int, str]] = []  # stack of (level, heading text)
    paras: list[tuple[str, int]] = []  # (text, page) of the chunk being built

    def heading_path() -> str:
        return " > ".join(h for _, h in path)

    overlap_only = False  # True when `paras` holds only text carried over from the last chunk

    def emit(keep_overlap: bool) -> None:
        nonlocal paras, overlap_only
        if not paras or overlap_only:
            paras = []
            overlap_only = False
            return
        text = "\n".join(p for p, _ in paras)
        chunks.append({
            "text": text,
            "page_start": paras[0][1],
            "page_end": paras[-1][1],
            "heading_path": heading_path(),
            "token_count": count_tokens(text),
        })
        if keep_overlap and overlap_tokens > 0:
            # keep trailing words of the last paragraph as overlap
            last_text, last_page = paras[-1]
            words = last_text.split()
            keep = int(overlap_tokens / 1.3)
            paras = [(" ".join(words[-keep:]), last_page)] if keep and len(words) > keep else [(last_text, last_page)]
            if count_tokens(paras[0][0]) > overlap_tokens * 2:
                paras = []
            overlap_only = bool(paras)
        else:
            paras = []

    for b in blocks:
        level = b.get("heading_level", 0)
        if level:
            emit(keep_overlap=False)
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, b["text"][:120]))
            continue
        for piece in _split_long(b["text"], chunk_tokens):
            current = sum(count_tokens(p) for p, _ in paras)
            if paras and current + count_tokens(piece) > chunk_tokens:
                emit(keep_overlap=True)
            paras.append((piece, b["page"]))
            overlap_only = False
    emit(keep_overlap=False)

    # Drop chunks that are only overlap leftovers or tiny noise (page numbers etc.)
    return [c for c in chunks if len(c["text"].split()) >= 8]

"""Gate 3: claim-level verification.

The answer is split into claims (one per sentence or bullet). Each claim is
checked against the chunks it cites with a local NLI model, which answers
"does this source text imply this claim?" as a probability.

A claim is supported when P(entailment) >= VERIFY_THRESHOLD for at least one
window of one cited chunk. Chunks are longer than one claim needs, so each is
split into overlapping windows of a few sentences and the best window counts.

The checker is a different model from the one that wrote the answer, so it
does not share the writer's mistakes.
"""
from __future__ import annotations

import re
import unicodedata

from trusttutor.config import settings
from trusttutor.models import get_verifier

_TAG = re.compile(r"\[S(\d+)(?:\s*,\s*S?(\d+))*\]")
# Sentences that describe the material rather than state a fact are not checked.
_META = re.compile(
    r"(not (covered|mentioned|discussed|described|explained|provided|stated)|"
    r"(the )?(sources?|material|passages?|text) (do|does|did)n'?t|do(es)? not (cover|mention|say|include|contain|give|provide|show)|"
    r"no information)",
    re.I,
)


def split_claims(answer: str) -> list[dict]:
    """Return [{"text": claim without tags, "raw": original, "tags": [1, 3]}] in order."""
    claims: list[dict] = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^([-*•]|\d+[.)])\s+", "", line)  # bullet markers
        if re.fullmatch(r"#{1,4}\s+.*", line) or (line.endswith(":") and len(line) < 80):
            continue  # headings like "## Advantages" or "Key points:"
        # split after sentence end, keeping trailing citation tags with their sentence
        parts = re.split(r"(?<=[.!?])((?:\s*\[S\d+(?:\s*,\s*S?\d+)*\])*)\s+(?=[A-Z(\"'])", line)
        sentences, buf = [], ""
        for i, p in enumerate(parts):
            buf += p or ""
            if i % 2 == 1:  # the captured trailing-tags group closes a sentence
                sentences.append(buf)
                buf = ""
        if buf.strip():
            sentences.append(buf)
        for s in sentences:
            raw = s.strip()
            tags: list[int] = []
            for m in _TAG.finditer(raw):
                for num in re.findall(r"\d+", m.group(0)):
                    if int(num) not in tags:
                        tags.append(int(num))
            text = re.sub(r"\s+", " ", _TAG.sub("", raw)).strip().replace("**", "")
            text = re.sub(r"\s+([.,;:!?])", r"\1", text)
            if len(text.split()) < 4:
                continue
            claims.append({"text": text, "raw": raw, "tags": tags, "meta": bool(_META.search(text))})
    return claims


def _norm(text: str) -> str:
    """NFKC turns PDF ligatures into letters ("ﬁrst" -> "first") so the model reads them."""
    return unicodedata.normalize("NFKC", text)


def _windows(text: str, size: int = 3) -> list[str]:
    """Overlapping windows of `size` sentences; every sentence is in at least one window."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", _norm(text).replace("\n", " ")) if s.strip()]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else []
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents) - size + 1)]


def remove_claims(answer: str, raws: list[str]) -> str:
    """Delete the given claim sentences from the answer and tidy what is left
    (empty bullets, leftover headings with nothing under them, blank lines)."""
    out = answer
    for raw in raws:
        out = out.replace(raw, "", 1)
    lines: list[str] = []
    for line in out.splitlines():
        s = line.strip()
        if re.fullmatch(r"([-*•]|\d+[.)])\s*", s):
            continue  # bullet whose only sentence was removed
        lines.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())
    # drop headings / "Key points:" lines left with no content before the next heading or the end
    def is_head(t: str) -> bool:
        return bool(re.fullmatch(r"#{1,4}\s+.*", t)) or (t.endswith(":") and len(t) < 80)

    kept: list[str] = []
    for i, line in enumerate(lines):
        if is_head(line.strip()):
            nxt = next((x.strip() for x in lines[i + 1:] if x.strip()), "")
            if not nxt or is_head(nxt):
                continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _all_windows(text: str) -> list[str]:
    """3-sentence windows, plus 5-sentence windows for facts the book spreads over more
    sentences (e.g. a definition in one sentence and its example two sentences later)."""
    out: list[str] = []
    for size in (3, 5):
        for w in _windows(text, size):
            if w not in out:
                out.append(w)
    return out


def _overlap(window: str, claim: str) -> int:
    words = lambda t: set(re.findall(r"[a-z0-9]+", t.lower()))  # noqa: E731
    return len(words(window) & words(claim))


def verify_answer(answer: str, hits: list[dict]) -> dict:
    """Check every claim. Returns {"claims": [...], "checked", "supported", "ratio"}."""
    claims = split_claims(answer)
    pairs: list[tuple[str, str]] = []
    owners: list[tuple[int, str]] = []  # (claim index, source label such as "S2" or "S1+S2") per pair
    for ci, c in enumerate(claims):
        if c["meta"]:
            continue
        claim = _norm(c["text"])
        tags = [t for t in c["tags"] if 1 <= t <= len(hits)]
        closest: list[str] = []
        for tag in tags:
            wins = _all_windows(hits[tag - 1]["chunk"]["text"])
            for w in wins:
                pairs.append((w, claim))
                owners.append((ci, f"S{tag}"))
            if wins:
                closest.append(max(wins, key=lambda w: _overlap(w, claim)))
        # A claim that merges facts from several cited sources is checked against
        # their closest windows read together, since no single source states all of it.
        if len(closest) > 1:
            pairs.append((" ".join(closest), claim))
            owners.append((ci, "+".join(f"S{t}" for t in tags)))
    scores = get_verifier().entailment(pairs) if pairs else []

    best: dict[int, tuple[float, str | None]] = {}
    for (ci, label), sc in zip(owners, scores):
        if ci not in best or sc > best[ci][0]:
            best[ci] = (sc, label)

    out, checked, supported = [], 0, 0
    for ci, c in enumerate(claims):
        if c["meta"]:
            status, score, src = "skipped", None, None
        else:
            checked += 1
            score, src = best.get(ci, (0.0, None))
            if not c["tags"]:
                status = "no_citation"
            elif score >= settings.verify_threshold:
                status = "supported"
                supported += 1
            else:
                status = "unsupported"
        out.append({
            "text": c["text"], "raw": c["raw"], "tags": [f"S{t}" for t in c["tags"]], "status": status,
            "score": None if score is None else round(float(score), 3),
            "best_source": src,
        })
    return {
        "claims": out, "checked": checked, "supported": supported,
        "ratio": (supported / checked) if checked else 1.0,
        "threshold": settings.verify_threshold, "policy": settings.verify_policy,
        "min_supported": settings.verify_trim_min if settings.verify_policy == "trim" else settings.verify_min_supported,
    }

"""Topic map for Learn mode: Units -> Topics, each topic tied to a page range.

Real study material rarely has clean headings (scanned or typed lecture notes put
"O(n2)" or "UNIT - 1" in big fonts), so the map is built from the *content*:

1. For every document, build a compact page index: for each page, the heading the
   reader saw (if any) and the first words of the text on that page.
2. The LLM turns the page index into an outline: units (the material's own unit or
   chapter names where it has them) and topics of a few pages each, with first and
   last page. The reply is cached, so this happens once per set of files.
3. Each chunk joins the topic whose page range holds its first page, so lessons and
   quizzes use exactly those pages.
4. The finished map is stored. Lessons and quizzes look topics up in the stored map, so a
   topic's key never changes under the student's feet; the map is rebuilt only when the
   material changes, when asked, or (on the next map load) when an LLM call failed last time.

If the LLM is unavailable or returns nothing usable for a document, the map falls
back to the headings the PDF reader found.
"""
from __future__ import annotations

import hashlib
import threading
import json
import re
from pathlib import Path

from trusttutor.answer import prompts
from trusttutor.llm.base import LLMError, get_llm
from trusttutor.store import db

_SKIP = re.compile(r"^(references|bibliography|homework|exercises|further reading|acknowledg|index\b|contents\b)", re.I)
_LABEL = re.compile(r"[a-z].*|\S{1,4}")  # "offset", "VPN": figure labels, not section titles
INTRO = "Introduction"
WEAK_BELOW = 0.6  # a topic whose latest quiz score is under 60% is shown as weak
PAGES_PER_CALL = 150
DOCS_PER_CALL = 6  # a small model tends to outline only the first file of a big batch

OUTLINE_SYSTEM = """You build the study outline of a course from a page index of its material.
Each page line shows the page number, the heading found on that page (if any) and the first
words of the page. Headings can be noisy (formulas, numbers, figure labels): judge from the text.

Return JSON only:
{"documents": [{"document_id": 12, "units": [
   {"title": "Unit 1: Searching and Sorting",
    "topics": [{"title": "Linear search", "first_page": 4, "last_page": 5}, ...]}]}]}

Rules:
1. Units are the material's own big parts (units, chapters, modules). Use their real names.
   If a document has no such parts, use one unit named after its subject.
2. Topics are teachable pieces, usually 1 to 6 pages, named the way a syllabus would name them
   ("Binary search tree insertion", "Round Robin scheduling"), not "Page 12" or a formula.
3. Topics are in page order, do not overlap, and together cover the teaching content.
4. Leave out covers, contents, prefaces, references, index pages and homework lists.
5. Use only page numbers that appear in the index.
6. Return one entry for EVERY document in the index, each with its own document_id."""


def _key(*parts: object) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:10]


def doc_title(doc: dict) -> str:
    """The document's first big heading (cached), else a tidy file name."""
    cached = db.get_doc_title(doc["id"])
    if cached:
        return cached
    title = ""
    try:
        from trusttutor.ingest.readers import read_file
        heads = [b for b in read_file(doc["stored_path"])["blocks"] if b["heading_level"]]
        top = min((b["heading_level"] for b in heads), default=0)
        first = next((b["text"] for b in heads if b["heading_level"] == top), "")
        if 3 <= len(first) <= 120:
            title = first
    except Exception:  # unreadable file: fall back to the name
        pass
    if not title:
        title = re.sub(r"[-_]+", " ", Path(doc["filename"]).stem).strip().capitalize()
    db.set_doc_title(doc["id"], title)
    return title


# --- page index and LLM outline ------------------------------------------------------

def _page_index(doc: dict, chunks: list[dict]) -> tuple[str, set[int]]:
    lines, pages, last_head = [], set(), None
    for c in chunks:
        p = c["page_start"]
        if p in pages:
            continue
        pages.add(p)
        head = (c.get("heading_path") or "").split(" > ")[-1].strip()
        text = re.sub(r"\s+", " ", c["text"])[:150]
        h = f" [heading: {head}]" if head and head != last_head else ""
        last_head = head or last_head
        lines.append(f"p{p}:{h} {text}")
    header = f"DOCUMENT {doc['id']}: {doc['filename']} ({doc.get('pages') or len(pages)} pages)"
    return header + "\n" + "\n".join(lines), pages


def _llm_outline(docs: list[dict], by_doc: dict[int, list[dict]], provider: str | None,
                 failed: set[int] | None = None) -> dict[int, list[dict]]:
    """{document_id: units} for the documents the LLM outlined well. Documents whose LLM call
    failed (network, rate limit) are added to `failed`, so the map can be retried later."""
    out: dict[int, list[dict]] = {}
    groups, cur, size = [], [], 0
    for d in docs:
        n = len({c["page_start"] for c in by_doc[d["id"]]})
        if cur and (size + n > PAGES_PER_CALL or len(cur) >= DOCS_PER_CALL):
            groups.append(cur)
            cur, size = [], 0
        cur.append(d)
        size += n
    if cur:
        groups.append(cur)
    queue = list(groups)
    while queue:  # files a batch reply left out are queued again, one per call
        group = queue.pop(0)
        index = {d["id"]: _page_index(d, by_doc[d["id"]]) for d in group}
        prompt = (f"{len(index)} documents (ids {', '.join(map(str, index))}).\n\n"
                  + "\n\n".join(text for text, _ in index.values()))
        try:
            reply = get_llm(provider).generate(OUTLINE_SYSTEM, prompt, temperature=0.0, max_tokens=8000).text
        except LLMError:
            if failed is not None:
                failed.update(index)
            continue
        try:
            data = parse_json(reply)
        except (ValueError, json.JSONDecodeError):
            data = {}
        for entry in data.get("documents", []) if isinstance(data.get("documents"), list) else []:
            try:
                did = int(entry.get("document_id"))
            except (TypeError, ValueError, AttributeError):
                continue
            if did in index and isinstance(entry, dict):
                units = _clean_units(entry.get("units", []), index[did][1])
                if units:
                    out[did] = units
        if len(group) > 1:
            queue.extend([d] for d in group if d["id"] not in out and d["id"] not in (failed or ()))
    return out


def _clean_units(units: list, pages: set[int]) -> list[dict]:
    if not pages:
        return []
    lo, hi = min(pages), max(pages)
    clean = []
    for u in units if isinstance(units, list) else []:
        topics = []
        for t in u.get("topics", []) if isinstance(u, dict) else []:
            try:
                a, b = int(t["first_page"]), int(t.get("last_page", t["first_page"]))
            except (KeyError, TypeError, ValueError):
                continue
            title = str(t.get("title", "")).strip()
            a, b = max(lo, min(a, hi)), max(lo, min(b, hi))
            if title and a <= b:
                topics.append({"title": title[:120], "first": a, "last": b})
        if topics:
            clean.append({"title": str(u.get("title", "")).strip()[:120] or "Unit", "topics": topics})
    return clean


# --- fallback: headings found by the PDF reader ----------------------------------------

def _section(heading_path: str, title: str) -> str:
    parts = [p.strip() for p in (heading_path or "").split(" > ") if p.strip()]
    if parts and parts[0].lower() == title.lower():
        parts = parts[1:]
    return " > ".join(parts) or INTRO


def _heading_units(doc: dict, chunks: list[dict]) -> list[dict]:
    title = doc_title(doc)
    topics: list[dict] = []
    for c in chunks:
        sec = _section(c.get("heading_path", ""), title)
        last = sec.split(" > ")[-1]
        if _SKIP.match(last):
            continue
        if _LABEL.fullmatch(last) and topics:
            sec = topics[-1]["title"]
        t = next((x for x in topics if x["title"] == sec), None)
        if t is None:
            topics.append({"title": sec, "first": c["page_start"], "last": c["page_end"], "chunk_ids": [c["id"]]})
        else:
            t["chunk_ids"].append(c["id"])
            t["last"] = max(t["last"], c["page_end"])
    return [{"title": title, "topics": topics}] if topics else []


# --- the map ---------------------------------------------------------------------------

def _mastery(entry: dict | None) -> dict | None:
    if not entry:
        return None
    ratio = entry["score"] / entry["total"] if entry["total"] else 0.0
    return {**entry, "ratio": round(ratio, 3), "weak": ratio < WEAK_BELOW}


def topic_map(collection_id: int, provider: str | None = None, use_llm: bool = True,
              rebuild: bool = False, retry_incomplete: bool = False) -> list[dict]:
    """[{key, title, document_id, filename, source, mastery, topics: [{key, title, pages, chunk_ids, mastery}]}]

    Served from the stored map when the material is unchanged. `rebuild` forces a new one;
    `retry_incomplete` rebuilds a map where an LLM call failed last time."""
    with _lock(collection_id):  # the map and the "read first" list can ask at the same moment
        return _topic_map(collection_id, provider, use_llm, rebuild, retry_incomplete)


_locks: dict[int, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock(collection_id: int) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(collection_id, threading.Lock())


def _topic_map(collection_id: int, provider: str | None, use_llm: bool, rebuild: bool,
               retry_incomplete: bool) -> list[dict]:
    chunks = db.collection_chunks(collection_id)
    docs = {d["id"]: d for d in db.list_documents(collection_id) if d["status"] == "ready"}
    signature = f"{sorted(docs)}:{len(chunks)}:{max((c['id'] for c in chunks), default=0)}:{use_llm}"
    stored = db.get_topic_map(collection_id)
    if stored and stored["signature"] == signature and not rebuild and (stored["complete"] or not retry_incomplete):
        units = stored["payload"]
    else:
        failed: set[int] = set()
        units = _build(collection_id, chunks, docs, provider, use_llm, failed)
        db.save_topic_map(collection_id, signature, not failed, units)
    scores = db.latest_scores(collection_id)
    for u in units:
        u["mastery"] = _mastery(scores.get(u["key"]))
        for t in u["topics"]:
            t["mastery"] = _mastery(scores.get(t["key"]))
    return units


def map_status(collection_id: int) -> dict:
    stored = db.get_topic_map(collection_id)
    return {"built_at": stored["created_at"] if stored else None, "complete": bool(stored and stored["complete"])}


def _build(collection_id: int, chunks: list[dict], docs: dict[int, dict], provider: str | None,
           use_llm: bool, failed: set[int]) -> list[dict]:
    by_doc: dict[int, list[dict]] = {}
    for c in chunks:
        if c["document_id"] in docs:
            by_doc.setdefault(c["document_id"], []).append(c)
    ordered = sorted((docs[i] for i in by_doc), key=lambda d: _doc_order(doc_title(d), d["filename"]))
    outlined = _llm_outline(ordered, by_doc, provider, failed) if use_llm else {}

    units_out: list[dict] = []
    for d in ordered:
        doc_chunks = by_doc[d["id"]]
        if d["id"] in outlined:
            units, source = outlined[d["id"]], "outline"
            flat = [t for u in units for t in u["topics"]]
            for t in flat:
                t["chunk_ids"] = []
            for c in doc_chunks:  # each chunk joins the topic whose pages hold its first page
                t = next((t for t in flat if t["first"] <= c["page_start"] <= t["last"]), None)
                if t is not None:
                    t["chunk_ids"].append(c["id"])
        else:
            units, source = _heading_units(d, doc_chunks), "headings"
        for u in units:
            topics = [{
                "key": f"{d['id']}-{_key(u['title'], t['title'], t['first'])}", "title": t["title"],
                "pages": [t["first"], t["last"]], "chunk_ids": t["chunk_ids"],
            } for t in u["topics"] if t["chunk_ids"]]
            if not topics:
                continue
            ukey = f"{d['id']}-u{_key(u['title'])}"
            units_out.append({"key": ukey, "title": u["title"], "document_id": d["id"], "filename": d["filename"],
                              "source": source, "topics": topics})
    return units_out


def _doc_order(title: str, filename: str) -> tuple:
    m = re.match(r"(\d+)", title)
    return (0, int(m.group(1)), title) if m else (1, 0, filename.lower())


def find(collection_id: int, key: str) -> dict:
    """{"unit", "topic" (None for a whole unit), "chunks"}"""
    for u in topic_map(collection_id):
        if key == u["key"]:
            return {"unit": u, "topic": None, "chunks": []}
        for t in u["topics"]:
            if t["key"] == key:
                return {"unit": u, "topic": t, "chunks": _chunks(t["chunk_ids"])}
    raise KeyError("topic_not_found")


def _chunks(ids: list[int]) -> list[dict]:
    found = db.chunks_by_ids(ids)
    return [found[i] for i in ids if i in found]


PATH_SYSTEM = """You order the units of a course for a beginner. You get unit titles.
Return JSON only: {"prerequisites": {"<unit title>": ["<earlier unit title>", ...]}}
List for each unit at most 3 other units from the list that should be studied first.
Use the titles exactly as given. Use [] when none are needed."""


def prerequisites(collection_id: int, provider: str | None = None) -> dict[str, list[str]]:
    """Suggested prerequisites between units (an LLM reading the titles only; cached)."""
    titles = list(dict.fromkeys(u["title"] for u in topic_map(collection_id)))
    if len(titles) < 2:
        return {}
    try:
        out = get_llm(provider).generate(PATH_SYSTEM, "\n".join(f"- {t}" for t in titles),
                                         temperature=0.0, max_tokens=2000).text
        data = parse_json(out).get("prerequisites", {})
    except (LLMError, ValueError, json.JSONDecodeError):
        return {}
    known = set(titles)
    return {t: [p for p in ps if p in known and p != t][:3]
            for t, ps in data.items() if t in known and isinstance(ps, list)}


def parse_json(text: str) -> dict:
    """Parse a JSON object from an LLM reply that may wrap it in ```json fences or prose."""
    text = text.strip()
    if text == prompts.NOT_FOUND:
        raise ValueError("NOT_FOUND")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("No JSON object in the reply")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data

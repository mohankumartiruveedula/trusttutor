"""Query expansion: make short forms like "DSA" findable.

Students type abbreviations ("Tell me about DSA") that never appear in their notes, which
spell the words out ("Data Structures and Algorithms"). Keyword search then finds nothing,
the embedding of a bare acronym is vague, the re-ranker scores everything low, and gate 1
refuses. Two steps fix that, both before gate 1:

1. Expand abbreviations, free and instant: long forms the material itself defines
   ("Translation Lookaside Buffer (TLB)", "TLB (translation lookaside buffer)") and a small
   built-in list of common syllabus abbreviations. "DSA" -> "DSA (Data Structures and Algorithms)".
2. Only if the best match is still below the gate-1 threshold: one LLM call rewrites the
   question as a textbook search query (abbreviations spelled out, standard terms added),
   and the better of the two searches is kept. Off-syllabus questions still score low
   after the rewrite, so they are still refused; gates 2 and 3 check the answer as before.
"""
from __future__ import annotations

import re
import threading

from trusttutor.llm.base import LLMError, get_llm
from trusttutor.store import db

COMMON = {
    "DSA": "Data Structures and Algorithms", "DS": "Data Structures", "DAA": "Design and Analysis of Algorithms",
    "OS": "Operating System", "DBMS": "Database Management System", "RDBMS": "Relational Database Management System",
    "CN": "Computer Networks", "OOP": "Object Oriented Programming", "OOPS": "Object Oriented Programming",
    "TOC": "Theory of Computation", "COA": "Computer Organization and Architecture", "SE": "Software Engineering",
    "AI": "Artificial Intelligence", "ML": "Machine Learning", "DL": "Deep Learning", "NLP": "Natural Language Processing",
    "CPU": "Central Processing Unit", "RAM": "Random Access Memory", "IPC": "Inter-Process Communication",
    "PCB": "Process Control Block", "TLB": "Translation Lookaside Buffer", "MMU": "Memory Management Unit",
    "VM": "Virtual Memory", "FCFS": "First Come First Served", "FIFO": "First In First Out", "LIFO": "Last In First Out",
    "SJF": "Shortest Job First", "SRTF": "Shortest Remaining Time First", "STCF": "Shortest Time-to-Completion First",
    "RR": "Round Robin", "MLFQ": "Multi-Level Feedback Queue", "LRU": "Least Recently Used", "MRU": "Most Recently Used",
    "LFU": "Least Frequently Used", "BST": "Binary Search Tree", "AVL": "AVL tree (self-balancing binary search tree)",
    "DFS": "Depth First Search", "BFS": "Breadth First Search", "DP": "Dynamic Programming", "MST": "Minimum Spanning Tree",
    "DAG": "Directed Acyclic Graph", "LCS": "Longest Common Subsequence", "ADT": "Abstract Data Type",
    "SQL": "Structured Query Language", "ACID": "Atomicity Consistency Isolation Durability", "ER": "Entity Relationship",
    "RAID": "Redundant Array of Independent Disks", "DMA": "Direct Memory Access", "ISR": "Interrupt Service Routine",
    "TCP": "Transmission Control Protocol", "UDP": "User Datagram Protocol", "IP": "Internet Protocol",
    "OSI": "Open Systems Interconnection", "DNS": "Domain Name System", "HTTP": "Hypertext Transfer Protocol",
}

_ABBR = re.compile(r"\b([A-Z][A-Za-z]?[A-Z0-9]{0,5}s?)\b")
_LONG_THEN_SHORT = re.compile(r"\b((?:[A-Za-z][\w-]*\s+){1,6}[A-Za-z][\w-]*)\s*\(\s*([A-Z][A-Z0-9]{1,6})s?\s*\)")
_SHORT_THEN_LONG = re.compile(r"\b([A-Z][A-Z0-9]{1,6})\s*\(\s*([A-Za-z][\w -]{3,60}?)\s*\)")
_STOP = {"a", "an", "the", "of", "and", "or", "in", "on", "for", "to", "with", "is", "are", "called", "known", "as"}

_lock = threading.Lock()
_mined: dict[int, tuple[int, dict[str, str]]] = {}  # collection -> (index version, {ABBR: long form})


def _initials(words: list[str]) -> str:
    parts = [p for w in words for p in w.split("-") if p]  # "Multi-Level" counts as M, L
    return "".join(p[0] for p in parts if p.lower() not in _STOP).upper()


def _mine(text: str, out: dict[str, str]) -> None:
    for long, short in _LONG_THEN_SHORT.findall(text):
        words = long.split()
        # keep only as many trailing words as the abbreviation has letters (plus stop words)
        for n in range(1, len(words) + 1):
            cand = words[-n:]
            if _initials(cand) == short.upper() or _initials(cand).startswith(short.upper()):
                out.setdefault(short.upper(), " ".join(cand))
                break
    for short, long in _SHORT_THEN_LONG.findall(text):
        if _initials(long.split()) == short.upper():
            out.setdefault(short.upper(), long.strip())


def material_abbreviations(collection_id: int) -> dict[str, str]:
    """Abbreviations the material defines, cached until the index changes."""
    c = db.get_collection(collection_id)
    version = c["index_version"] if c else -1
    with _lock:
        hit = _mined.get(collection_id)
        if hit and hit[0] == version:
            return hit[1]
    found: dict[str, str] = {}
    for ch in db.collection_chunks(collection_id):
        _mine(ch["text"], found)
    with _lock:
        _mined[collection_id] = (version, found)
    return found


def expand_abbreviations(collection_id: int, question: str) -> str:
    """'Tell me about DSA' -> 'Tell me about DSA (Data Structures and Algorithms)'."""
    known: dict[str, str] | None = None
    out, done = question, set()
    for m in _ABBR.finditer(question):
        tok = m.group(1)
        key = tok[:-1] if tok.endswith("s") and tok[:-1].isupper() else tok
        if not key.isupper() or len(key) < 2 or key in done:
            continue
        if known is None:
            known = {**COMMON, **material_abbreviations(collection_id)}  # the material's own wins
        long = known.get(key.upper())
        if long and long.lower() not in question.lower():
            out = out.replace(tok, f"{tok} ({long})", 1)
            done.add(key)
    return out


REWRITE_SYSTEM = """You turn a student's question into a search query for their textbook.
Spell out every abbreviation, use the standard technical terms a textbook would use, and keep
the subject of the question. Reply with the query only, one line, no answer and no quotes."""


_ASK_WORDS = _STOP | {"what", "which", "who", "whom", "why", "how", "when", "where", "does", "do", "did", "can", "could",
                      "would", "should", "tell", "me", "about", "explain", "describe", "define", "give", "list",
                      "write", "short", "note", "notes", "brief", "briefly", "detail", "please", "i", "my", "you",
                      "it", "its", "this", "that", "these", "those", "be", "was", "were", "by", "from", "at", "into",
                      "difference", "between", "compare", "example", "examples", "mean", "means", "meant"}


def _content_words(text: str) -> set[str]:
    return {w.lower()[:5] for w in re.findall(r"[A-Za-z0-9]+", text)
            if w.lower() not in _ASK_WORDS and not (w.isupper() and len(w) <= 7)}


def keeps_subject(question: str, rewritten: str) -> bool:
    """The rewrite may spell out and add terms, but must keep every content word of the
    question, so it cannot drift to a different topic and slip past gate 1."""
    return _content_words(question) <= _content_words(rewritten)


def rewrite_query(question: str, provider: str | None = None) -> str | None:
    try:
        text = get_llm(provider).generate(REWRITE_SYSTEM, question, temperature=0.0, max_tokens=80).text
    except LLMError:
        return None
    line = text.strip().splitlines()[0].strip().strip('"\'') if text.strip() else ""
    line = line[:300]
    return line if line and keeps_subject(question, line) else None

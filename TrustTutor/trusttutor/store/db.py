"""SQLite storage: schema and small query helpers.

One database file holds collections, documents, chunks, the answer log and
the LLM cache. Each call opens a short-lived connection, which keeps things
safe when FastAPI runs ingestion in a background thread.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from trusttutor.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    index_version INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    filename      TEXT NOT NULL,
    stored_path   TEXT NOT NULL,
    doc_type      TEXT NOT NULL DEFAULT 'notes',   -- syllabus | notes | textbook | past_paper
    year          INTEGER,
    sha256        TEXT NOT NULL,
    pages         INTEGER DEFAULT 0,
    ocr_pages     INTEGER DEFAULT 0,
    chunk_count   INTEGER DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'processing', -- processing | ready | failed
    error         TEXT,
    created_at    TEXT NOT NULL,
    UNIQUE (collection_id, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    collection_id INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    page_start   INTEGER NOT NULL,
    page_end     INTEGER NOT NULL,
    heading_path TEXT DEFAULT '',
    text         TEXT NOT NULL,
    token_count  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

CREATE TABLE IF NOT EXISTS qa_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id   INTEGER,
    question        TEXT NOT NULL,
    mode            TEXT NOT NULL,
    marks           INTEGER,
    answer          TEXT,
    verdict         TEXT NOT NULL,        -- answered | refused | error
    refusal_gate    TEXT,
    citations       TEXT,                 -- JSON
    evidence        TEXT,                 -- JSON
    provider        TEXT,
    model           TEXT,
    latency_ms      INTEGER,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS doc_titles (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    title       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quizzes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    topic_key     TEXT NOT NULL,
    topic_title   TEXT NOT NULL,
    questions     TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS topic_maps (
    collection_id INTEGER PRIMARY KEY REFERENCES collections(id) ON DELETE CASCADE,
    signature     TEXT NOT NULL,          -- which files/chunks the map was built from
    complete      INTEGER NOT NULL,       -- 0 if the LLM failed for some file (headings used there)
    payload       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS learn_state (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    topic_key     TEXT NOT NULL,
    kind          TEXT NOT NULL,          -- lesson | quiz | result
    payload       TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (collection_id, topic_key, kind)
);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_id       INTEGER NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    topic_key     TEXT NOT NULL,
    score         REAL NOT NULL,
    total         INTEGER NOT NULL,
    details       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_cache (
    key        TEXT PRIMARY KEY,
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,
    response   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_init_lock = threading.Lock()
_initialised_for: set[str] = set()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _db_path() -> Path:
    return settings.db_path


def init_db() -> None:
    settings.ensure_dirs()
    path = str(_db_path())
    with _init_lock:
        if path in _initialised_for:
            return
        con = sqlite3.connect(path)
        try:
            con.executescript(SCHEMA)
            con.commit()
        finally:
            con.close()
        _initialised_for.add(path)


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    init_db()
    con = sqlite3.connect(str(_db_path()), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def rows(sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
    with connect() as con:
        return [dict(r) for r in con.execute(sql, params).fetchall()]


def one(sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
    with connect() as con:
        r = con.execute(sql, params).fetchone()
        return dict(r) if r else None


def execute(sql: str, params: tuple | list = ()) -> int:
    """Run a write statement and return lastrowid."""
    with connect() as con:
        cur = con.execute(sql, params)
        return cur.lastrowid


# --- collections -----------------------------------------------------------

def create_collection(name: str, description: str = "") -> dict:
    cid = execute(
        "INSERT INTO collections(name, description, created_at) VALUES (?,?,?)",
        (name.strip(), description.strip(), now()),
    )
    return get_collection(cid)


def get_collection(cid: int) -> dict | None:
    return one("SELECT * FROM collections WHERE id=?", (cid,))


def list_collections() -> list[dict]:
    return rows(
        """SELECT c.*,
                  (SELECT COUNT(*) FROM documents d WHERE d.collection_id=c.id) AS document_count,
                  (SELECT COUNT(*) FROM chunks k WHERE k.collection_id=c.id) AS chunk_count
           FROM collections c ORDER BY c.created_at DESC"""
    )


def delete_collection(cid: int) -> None:
    execute("DELETE FROM chunks WHERE collection_id=?", (cid,))
    execute("DELETE FROM collections WHERE id=?", (cid,))


def bump_index_version(cid: int) -> None:
    execute("UPDATE collections SET index_version = index_version + 1 WHERE id=?", (cid,))


# --- documents -------------------------------------------------------------

def add_document(collection_id: int, filename: str, stored_path: str, doc_type: str,
                 year: int | None, sha256: str) -> int:
    return execute(
        """INSERT INTO documents(collection_id, filename, stored_path, doc_type, year, sha256, status, created_at)
           VALUES (?,?,?,?,?,?, 'processing', ?)""",
        (collection_id, filename, stored_path, doc_type, year, sha256, now()),
    )


def find_document_by_hash(collection_id: int, sha256: str) -> dict | None:
    return one("SELECT * FROM documents WHERE collection_id=? AND sha256=?", (collection_id, sha256))


def get_document(doc_id: int) -> dict | None:
    return one("SELECT * FROM documents WHERE id=?", (doc_id,))


def list_documents(collection_id: int) -> list[dict]:
    return rows("SELECT * FROM documents WHERE collection_id=? ORDER BY created_at DESC", (collection_id,))


def update_document(doc_id: int, **fields: Any) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    execute(f"UPDATE documents SET {cols} WHERE id=?", (*fields.values(), doc_id))


def delete_document(doc_id: int) -> None:
    execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
    execute("DELETE FROM documents WHERE id=?", (doc_id,))


# --- chunks ----------------------------------------------------------------

def insert_chunks(document_id: int, collection_id: int, chunks: list[dict]) -> None:
    with connect() as con:
        con.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
        con.executemany(
            """INSERT INTO chunks(document_id, collection_id, seq, page_start, page_end, heading_path, text, token_count)
               VALUES (?,?,?,?,?,?,?,?)""",
            [
                (document_id, collection_id, i, c["page_start"], c["page_end"], c.get("heading_path", ""),
                 c["text"], c["token_count"])
                for i, c in enumerate(chunks)
            ],
        )


def collection_chunks(collection_id: int) -> list[dict]:
    """All chunks of ready documents in a collection, in a stable order."""
    return rows(
        """SELECT k.*, d.filename, d.doc_type FROM chunks k
           JOIN documents d ON d.id = k.document_id
           WHERE k.collection_id=? AND d.status='ready'
           ORDER BY k.id""",
        (collection_id,),
    )


def chunks_by_ids(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    found = rows(
        f"""SELECT k.*, d.filename, d.doc_type FROM chunks k
            JOIN documents d ON d.id = k.document_id WHERE k.id IN ({marks})""",
        ids,
    )
    return {r["id"]: r for r in found}


# --- answer log --------------------------------------------------------------

def log_answer(entry: dict) -> int:
    return execute(
        """INSERT INTO qa_log(collection_id, question, mode, marks, answer, verdict, refusal_gate,
                              citations, evidence, provider, model, latency_ms, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            entry.get("collection_id"), entry["question"], entry["mode"], entry.get("marks"),
            entry.get("answer"), entry["verdict"], entry.get("refusal_gate"),
            json.dumps(entry.get("citations", [])), json.dumps(entry.get("evidence", [])),
            entry.get("provider"), entry.get("model"), entry.get("latency_ms"), now(),
        ),
    )


def history(collection_id: int, limit: int = 50) -> list[dict]:
    out = rows(
        "SELECT * FROM qa_log WHERE collection_id=? ORDER BY id DESC LIMIT ?", (collection_id, limit)
    )
    for r in out:
        r["citations"] = json.loads(r["citations"] or "[]")
        r["evidence"] = json.loads(r["evidence"] or "[]")
    return out


# --- LLM cache ---------------------------------------------------------------

def cache_get(key: str) -> str | None:
    r = one("SELECT response FROM llm_cache WHERE key=?", (key,))
    return r["response"] if r else None


def cache_put(key: str, provider: str, model: str, response: str) -> None:
    execute(
        "INSERT OR REPLACE INTO llm_cache(key, provider, model, response, created_at) VALUES (?,?,?,?,?)",
        (key, provider, model, response, now()),
    )


# --- learn mode ----------------------------------------------------------------

def get_doc_title(document_id: int) -> str | None:
    r = one("SELECT title FROM doc_titles WHERE document_id=?", (document_id,))
    return r["title"] if r else None


def set_doc_title(document_id: int, title: str) -> None:
    execute("INSERT OR REPLACE INTO doc_titles(document_id, title) VALUES (?,?)", (document_id, title))


def save_quiz(collection_id: int, topic_key: str, topic_title: str, questions: list[dict]) -> int:
    return execute(
        "INSERT INTO quizzes(collection_id, topic_key, topic_title, questions, created_at) VALUES (?,?,?,?,?)",
        (collection_id, topic_key, topic_title, json.dumps(questions), now()),
    )


def get_quiz(quiz_id: int) -> dict | None:
    r = one("SELECT * FROM quizzes WHERE id=?", (quiz_id,))
    if r:
        r["questions"] = json.loads(r["questions"])
    return r


def save_attempt(quiz: dict, score: float, total: int, details: list[dict]) -> int:
    return execute(
        "INSERT INTO quiz_attempts(quiz_id, collection_id, topic_key, score, total, details, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (quiz["id"], quiz["collection_id"], quiz["topic_key"], score, total, json.dumps(details), now()),
    )


def get_topic_map(collection_id: int) -> dict | None:
    r = one("SELECT * FROM topic_maps WHERE collection_id=?", (collection_id,))
    if r:
        r["payload"] = json.loads(r["payload"])
    return r


def save_topic_map(collection_id: int, signature: str, complete: bool, units: list[dict]) -> None:
    execute("INSERT OR REPLACE INTO topic_maps(collection_id, signature, complete, payload, created_at) VALUES (?,?,?,?,?)",
            (collection_id, signature, int(complete), json.dumps(units), now()))


def save_learn_state(collection_id: int, topic_key: str, kind: str, payload: dict) -> None:
    execute("INSERT OR REPLACE INTO learn_state(collection_id, topic_key, kind, payload, updated_at) VALUES (?,?,?,?,?)",
            (collection_id, topic_key, kind, json.dumps(payload), now()))


def clear_learn_state(collection_id: int, topic_key: str, kind: str) -> None:
    execute("DELETE FROM learn_state WHERE collection_id=? AND topic_key=? AND kind=?", (collection_id, topic_key, kind))


def get_learn_state(collection_id: int, topic_key: str) -> dict:
    """{"lesson": ..., "quiz": ..., "result": ..., "last": kind most recently saved} (missing kinds are None)."""
    out: dict = {"lesson": None, "quiz": None, "result": None, "last": None}
    for r in rows("SELECT kind, payload FROM learn_state WHERE collection_id=? AND topic_key=? ORDER BY updated_at, rowid",
                  (collection_id, topic_key)):
        out[r["kind"]] = json.loads(r["payload"])
        out["last"] = r["kind"]
    return out


def latest_scores(collection_id: int) -> dict[str, dict]:
    """Latest quiz result per topic: {topic_key: {"score", "total", "attempts"}}."""
    out: dict[str, dict] = {}
    for r in rows("SELECT topic_key, score, total FROM quiz_attempts WHERE collection_id=? ORDER BY id",
                  (collection_id,)):
        prev = out.get(r["topic_key"], {"attempts": 0})
        out[r["topic_key"]] = {"score": r["score"], "total": r["total"], "attempts": prev["attempts"] + 1}
    return out

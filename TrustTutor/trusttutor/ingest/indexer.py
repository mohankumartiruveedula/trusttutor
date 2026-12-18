"""Ingest a document end to end and keep each collection's search indexes.

ingest_document():  file -> blocks (readers) -> chunks (chunker) -> SQLite
rebuild_index():    all chunks of a collection -> embeddings -> FAISS index on disk

The FAISS index is rebuilt for the whole collection whenever a document is
added or removed. For a few thousand chunks this takes seconds on a GPU and
keeps the code simple (no partial updates to get wrong).
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from trusttutor.config import settings
from trusttutor.ingest.chunker import chunk_blocks
from trusttutor.ingest.readers import SUPPORTED, read_file
from trusttutor.models import get_embedder
from trusttutor.store import db

log = logging.getLogger(__name__)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collection_index_dir(collection_id: int) -> Path:
    return settings.index_dir / str(collection_id)


def save_upload(collection_id: int, src_name: str, data: bytes) -> Path:
    folder = settings.uploads_dir / str(collection_id)
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in Path(src_name).name).strip() or "upload"
    dest = folder / safe
    n = 1
    while dest.exists():
        dest = folder / f"{Path(safe).stem}_{n}{Path(safe).suffix}"
        n += 1
    dest.write_bytes(data)
    return dest


def register_document(collection_id: int, path: Path, filename: str, doc_type: str = "notes",
                      year: int | None = None) -> tuple[int, bool]:
    """Create the documents row. Returns (doc_id, is_duplicate)."""
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Supported: {', '.join(sorted(SUPPORTED))}")
    digest = sha256_of(path)
    existing = db.find_document_by_hash(collection_id, digest)
    if existing:
        return existing["id"], True
    doc_id = db.add_document(collection_id, filename, str(path), doc_type, year, digest)
    return doc_id, False


def process_document(doc_id: int, rebuild: bool = True) -> dict:
    """Read, chunk and index one registered document. Safe to run in a background thread."""
    doc = db.get_document(doc_id)
    if not doc:
        raise ValueError(f"Document {doc_id} not found")
    try:
        result = read_file(doc["stored_path"])
        chunks = chunk_blocks(result["blocks"])
        if not chunks:
            raise ValueError("No readable text found (scanned PDF without OCR, or an empty file).")
        db.insert_chunks(doc_id, doc["collection_id"], chunks)
        heads = [b for b in result["blocks"] if b["heading_level"]]
        if heads:  # chapter title for Learn mode's topic map
            top = min(b["heading_level"] for b in heads)
            first = next(b["text"] for b in heads if b["heading_level"] == top)
            if 3 <= len(first) <= 120:
                db.set_doc_title(doc_id, first)
        db.update_document(doc_id, pages=result["pages"], ocr_pages=result["ocr_pages"],
                           chunk_count=len(chunks), status="ready", error=None)
        if rebuild:
            rebuild_index(doc["collection_id"])
        return db.get_document(doc_id)
    except Exception as e:  # keep the error visible in the UI
        log.exception("Ingest failed for document %s", doc_id)
        db.update_document(doc_id, status="failed", error=str(e)[:500])
        raise


def ingest_file(collection_id: int, path: str | Path, doc_type: str = "notes", year: int | None = None,
                copy: bool = True, rebuild: bool = True) -> dict:
    """Convenience for scripts: copy a file into the collection and ingest it now."""
    path = Path(path)
    stored = save_upload(collection_id, path.name, path.read_bytes()) if copy else path
    doc_id, dup = register_document(collection_id, stored, path.name, doc_type, year)
    if dup:
        if copy:
            stored.unlink(missing_ok=True)
        return db.get_document(doc_id)
    return process_document(doc_id, rebuild=rebuild)


def remove_document(doc_id: int) -> None:
    doc = db.get_document(doc_id)
    if not doc:
        return
    db.delete_document(doc_id)
    try:
        Path(doc["stored_path"]).unlink(missing_ok=True)
    except OSError:
        pass
    rebuild_index(doc["collection_id"])


def remove_collection(collection_id: int) -> None:
    db.delete_collection(collection_id)
    shutil.rmtree(collection_index_dir(collection_id), ignore_errors=True)
    shutil.rmtree(settings.uploads_dir / str(collection_id), ignore_errors=True)


def rebuild_index(collection_id: int) -> int:
    """Embed every ready chunk in the collection and write the FAISS index. Returns chunk count."""
    import faiss

    chunks = db.collection_chunks(collection_id)
    out = collection_index_dir(collection_id)
    out.mkdir(parents=True, exist_ok=True)
    if not chunks:
        for f in ("faiss.index", "chunk_ids.json"):
            (out / f).unlink(missing_ok=True)
        db.bump_index_version(collection_id)
        return 0
    embedder = get_embedder()
    texts = [_passage_text(c) for c in chunks]
    vecs = embedder.embed_passages(texts).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out / "faiss.index"))
    (out / "chunk_ids.json").write_text(json.dumps({
        "chunk_ids": [c["id"] for c in chunks],
        "embed_model": getattr(embedder, "name", "unknown"),
    }))
    db.bump_index_version(collection_id)
    return len(chunks)


def _passage_text(chunk: dict) -> str:
    """Text that gets embedded: heading path adds context ("Deadlocks > Banker's algorithm")."""
    if chunk.get("heading_path"):
        return f"{chunk['heading_path']}\n{chunk['text']}"
    return chunk["text"]


def load_index(collection_id: int):
    """Return (faiss_index, chunk_ids) or (None, []) when the collection has no index."""
    import faiss

    folder = collection_index_dir(collection_id)
    idx_path, ids_path = folder / "faiss.index", folder / "chunk_ids.json"
    if not idx_path.exists() or not ids_path.exists():
        return None, []
    meta = json.loads(ids_path.read_text())
    return faiss.read_index(str(idx_path)), meta["chunk_ids"]


def embed_query(text: str) -> np.ndarray:
    return get_embedder().embed_query(text)

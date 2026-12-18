"""FastAPI backend.

Run:  uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs  (try every endpoint from the browser)

When the React app has been built (web/dist exists), it is served from the
same server at http://localhost:8000, so the demo needs only one command.
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from trusttutor.answer.pipeline import MODES, answer_question
from trusttutor.config import ROOT_DIR, settings
from trusttutor.ingest import indexer
from trusttutor.ingest import queue as ingest_queue
from trusttutor.ingest.readers import SUPPORTED
from trusttutor.learn import quiz as learn_quiz_mod
from trusttutor.learn import teach as learn_teach_mod
from trusttutor.learn import topics as learn_topics
from trusttutor.llm.base import LLMError
from trusttutor.models import pick_device
from trusttutor.store import db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

def _warm_up() -> None:
    """Load the embedder and re-ranker onto the GPU and run them once, so the
    first question in a demo is as fast as the rest (~15 s saved)."""
    try:
        from trusttutor.models import get_embedder, get_reranker, get_verifier
        get_embedder().embed_query("warm up")
        get_reranker().score("warm up", ["warm up"])
        get_verifier().entailment([("warm up", "warm up")])
        logging.getLogger("trusttutor").info("Models loaded and warmed up.")
    except Exception:
        logging.getLogger("trusttutor").exception("Model warm-up failed (they will load on first use)")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    if os.getenv("TT_WARMUP", "1") == "1":
        threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="TrustTutor API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DOC_TYPES = ("syllabus", "notes", "textbook", "past_paper")


# --- health / settings --------------------------------------------------------

@app.get("/api/health")
def health() -> dict:
    model = {"gemini": settings.gemini_model, "groq": settings.groq_model,
             "ollama": settings.ollama_model}.get(settings.llm_provider, "?")
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_model": model,
        "keys": {"gemini": bool(settings.gemini_api_key), "groq": bool(settings.groq_api_key)},
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model,
        "verify_model": settings.verify_model,
        "device": pick_device(),
        "refuse_threshold": settings.refuse_threshold,
        "modes": MODES,
    }


# --- collections ----------------------------------------------------------------

class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = ""


@app.get("/api/collections")
def list_collections() -> list[dict]:
    return [{**c, "indexing": ingest_queue.pending(c["id"])} for c in db.list_collections()]


@app.post("/api/collections", status_code=201)
def create_collection(body: CollectionIn) -> dict:
    if any(c["name"].lower() == body.name.strip().lower() for c in db.list_collections()):
        raise HTTPException(409, "A collection with this name already exists.")
    return db.create_collection(body.name, body.description)


@app.delete("/api/collections/{cid}", status_code=204)
def delete_collection(cid: int) -> None:
    if not db.get_collection(cid):
        raise HTTPException(404, "Collection not found")
    indexer.remove_collection(cid)


# --- documents --------------------------------------------------------------------

@app.get("/api/collections/{cid}/documents")
def list_documents(cid: int) -> list[dict]:
    if not db.get_collection(cid):
        raise HTTPException(404, "Collection not found")
    return db.list_documents(cid)


@app.post("/api/collections/{cid}/documents", status_code=202)
async def upload_document(
    cid: int,
    file: UploadFile = File(...),
    doc_type: str = Form("notes"),
    year: int | None = Form(None),
) -> dict:
    if not db.get_collection(cid):
        raise HTTPException(404, "Collection not found")
    if doc_type not in DOC_TYPES:
        raise HTTPException(400, f"doc_type must be one of {DOC_TYPES}")
    name = file.filename or "upload"
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type. Upload one of: {', '.join(sorted(SUPPORTED))}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "The file is empty.")
    stored = indexer.save_upload(cid, name, data)
    doc_id, dup = indexer.register_document(cid, stored, name, doc_type, year)
    if dup:
        stored.unlink(missing_ok=True)
        return {**db.get_document(doc_id), "duplicate": True}
    ingest_queue.submit(cid, doc_id)
    return {**db.get_document(doc_id), "duplicate": False}


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: int) -> None:
    if not db.get_document(doc_id):
        raise HTTPException(404, "Document not found")
    indexer.remove_document(doc_id)


@app.get("/api/documents/{doc_id}/file")
def document_file(doc_id: int):
    doc = db.get_document(doc_id)
    if not doc or not Path(doc["stored_path"]).exists():
        raise HTTPException(404, "File not found")
    media = "application/pdf" if doc["stored_path"].lower().endswith(".pdf") else "text/plain; charset=utf-8"
    # inline so the browser opens the PDF; the front end adds #page=N
    return FileResponse(doc["stored_path"], media_type=media,
                        headers={"Content-Disposition": f'inline; filename="{doc["filename"]}"'})


@app.get("/api/chunks/{chunk_id}")
def get_chunk(chunk_id: int) -> dict:
    found = db.chunks_by_ids([chunk_id])
    if chunk_id not in found:
        raise HTTPException(404, "Chunk not found")
    return found[chunk_id]


# --- asking -------------------------------------------------------------------------

class AskIn(BaseModel):
    collection_id: int | None = None
    question: str = Field(min_length=1, max_length=2000)
    mode: str = "trusttutor"
    marks: int | None = None
    provider: str | None = None


@app.post("/api/ask")
def ask(body: AskIn) -> dict:
    if body.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    if body.mode != "llm_only":
        if body.collection_id is None or not db.get_collection(body.collection_id):
            raise HTTPException(400, "Pick a collection first.")
    try:
        return answer_question(body.collection_id, body.question, mode=body.mode,
                               marks=body.marks, provider=body.provider)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/collections/{cid}/history")
def history(cid: int, limit: int = 30) -> list[dict]:
    return db.history(cid, limit)


# --- learn mode ---------------------------------------------------------------------

def _need_collection(cid: int) -> None:
    if not db.get_collection(cid):
        raise HTTPException(404, "Knowledge base not found")


@app.get("/api/collections/{cid}/topics")
def topics(cid: int, rebuild: bool = False) -> list[dict]:
    _need_collection(cid)
    return learn_topics.topic_map(cid, rebuild=rebuild, retry_incomplete=True)


def _learn_error(e: Exception) -> HTTPException:
    """Errors with a code the UI turns into a plain-language card."""
    msg = str(e).strip("'\"")
    if msg == "topic_not_found":
        return HTTPException(404, {"code": "topic_not_found", "message": "That topic is not in the current topic map."})
    if isinstance(e, KeyError):
        return HTTPException(400, {"code": "pick_topic", "message": msg})
    if isinstance(e, LLMError):
        return HTTPException(502, {"code": "llm", "message": msg})
    return HTTPException(422, {"code": "no_material", "message": msg})


@app.get("/api/collections/{cid}/prerequisites")
def prerequisites(cid: int) -> dict:
    _need_collection(cid)
    return learn_topics.prerequisites(cid)


class TopicIn(BaseModel):
    collection_id: int
    topic_key: str
    revise: bool = False
    focus: list[str] | None = None
    n: int = Field(10, ge=2, le=12)
    provider: str | None = None


@app.post("/api/learn/teach")
def learn_teach(body: TopicIn) -> dict:
    _need_collection(body.collection_id)
    try:
        lesson = learn_teach_mod.teach(body.collection_id, body.topic_key, body.provider,
                                       revise=body.revise, focus=body.focus)
    except (KeyError, LLMError) as e:
        raise _learn_error(e)
    if lesson["verdict"] != "error":
        db.save_learn_state(body.collection_id, body.topic_key, "lesson", lesson)
    return lesson


@app.post("/api/learn/quiz")
def learn_quiz(body: TopicIn) -> dict:
    _need_collection(body.collection_id)
    try:
        quiz = learn_quiz_mod.make_quiz(body.collection_id, body.topic_key, body.n, body.provider)
        db.save_learn_state(body.collection_id, body.topic_key, "quiz", quiz)
        db.clear_learn_state(body.collection_id, body.topic_key, "result")  # a new quiz replaces the old result
        return quiz
    except (KeyError, ValueError, LLMError) as e:
        raise _learn_error(e)


@app.get("/api/collections/{cid}/final")
def final_status(cid: int) -> dict:
    _need_collection(cid)
    return learn_quiz_mod.final_status(cid)


class FinalIn(BaseModel):
    collection_id: int
    provider: str | None = None


@app.post("/api/learn/final")
def learn_final(body: FinalIn) -> dict:
    _need_collection(body.collection_id)
    try:
        quiz = learn_quiz_mod.make_final(body.collection_id, body.provider)
    except PermissionError as e:
        raise HTTPException(403, {"code": "final_locked", "message": str(e)})
    except (KeyError, ValueError, LLMError) as e:
        raise _learn_error(e)
    db.save_learn_state(body.collection_id, learn_quiz_mod.FINAL_KEY, "quiz", quiz)
    db.clear_learn_state(body.collection_id, learn_quiz_mod.FINAL_KEY, "result")
    return quiz


class SubmitIn(BaseModel):
    answers: list[int | str | None]
    provider: str | None = None


@app.post("/api/learn/quiz/{quiz_id}/submit")
def learn_submit(quiz_id: int, body: SubmitIn) -> dict:
    try:
        result = learn_quiz_mod.grade(quiz_id, body.answers, body.provider)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    quiz = db.get_quiz(quiz_id)
    db.save_learn_state(quiz["collection_id"], quiz["topic_key"], "result", result)
    return result


@app.get("/api/learn/saved")
def learn_saved(collection_id: int, topic_key: str) -> dict:
    """The last lesson, quiz and quiz result for a topic, so they survive switching topics or reloading."""
    return db.get_learn_state(collection_id, topic_key)


# --- serve the built React app (production / demo) ---------------------------------

_dist = ROOT_DIR / "web" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        target = _dist / path
        if path and target.is_file():
            return FileResponse(target)
        return FileResponse(_dist / "index.html")

"""One background worker that ingests uploaded files one at a time.

Uploading 30 chapter PDFs at once used to start 30 parallel jobs, each rebuilding the
whole search index. Now every upload joins one queue: files are read and chunked in
order, and a collection's index is rebuilt once, when its last queued file is done.
The UI shows "Indexing…" for a collection until then.
"""
from __future__ import annotations

import logging
import queue
import threading
from collections import Counter

from trusttutor.ingest import indexer

log = logging.getLogger("trusttutor")

_q: "queue.Queue[tuple[int, int]]" = queue.Queue()
_pending: Counter = Counter()  # collection_id -> files queued or being processed
_lock = threading.Lock()
_worker: threading.Thread | None = None


def _run() -> None:
    while True:
        cid, doc_id = _q.get()
        try:
            indexer.process_document(doc_id, rebuild=False)
        except Exception:  # the error is stored on the document row and shown in the UI
            pass
        with _lock:
            last = _pending[cid] == 1
        try:
            if last:
                indexer.rebuild_index(cid)
        except Exception:
            log.exception("Index rebuild failed for collection %s", cid)
        finally:
            with _lock:
                _pending[cid] -= 1
                if _pending[cid] <= 0:
                    del _pending[cid]
            _q.task_done()


def submit(collection_id: int, doc_id: int) -> None:
    global _worker
    with _lock:
        _pending[collection_id] += 1
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run, name="ingest-worker", daemon=True)
            _worker.start()
    _q.put((collection_id, doc_id))


def pending(collection_id: int) -> int:
    """Files of this collection still waiting or being processed (index not yet rebuilt)."""
    with _lock:
        return _pending.get(collection_id, 0)


def wait(timeout: float | None = None) -> None:
    """For tests and scripts: block until the queue is empty."""
    _q.join()

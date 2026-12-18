from __future__ import annotations

import time

from fastapi.testclient import TestClient

from api.main import app
from trusttutor.ingest import queue as ingest_queue
from tests.conftest import OS_NOTES


def test_api_end_to_end(env):
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        col = client.post("/api/collections", json={"name": "Operating Systems"}).json()
        assert client.post("/api/collections", json={"name": "operating systems"}).status_code == 409

        r = client.post(f"/api/collections/{col['id']}/documents",
                        files={"file": ("os_notes.md", OS_NOTES.encode(), "text/markdown")},
                        data={"doc_type": "notes"})
        assert r.status_code == 202, r.text
        doc_id = r.json()["id"]
        for _ in range(50):
            docs = client.get(f"/api/collections/{col['id']}/documents").json()
            if docs[0]["status"] != "processing":
                break
            time.sleep(0.1)
        assert docs[0]["status"] == "ready", docs[0]
        ingest_queue.wait()
        assert client.get("/api/collections").json()[0]["indexing"] == 0

        bad = client.post(f"/api/collections/{col['id']}/documents",
                          files={"file": ("x.docx", b"abc", "application/octet-stream")})
        assert bad.status_code == 400

        env["llm"].reply = "Paging maps pages to frames using a page table [S1]."
        ans = client.post("/api/ask", json={"collection_id": col["id"], "question": "What is paging?",
                                             "mode": "trusttutor", "marks": 2}).json()
        assert ans["verdict"] == "answered" and ans["citations"]

        off = client.post("/api/ask", json={"collection_id": col["id"],
                                             "question": "Who painted the Mona Lisa?"}).json()
        assert off["verdict"] == "refused"

        assert client.get(f"/api/documents/{doc_id}/file").status_code == 200
        assert len(client.get(f"/api/collections/{col['id']}/history").json()) == 2
        assert client.delete(f"/api/documents/{doc_id}").status_code == 204
        assert client.delete(f"/api/collections/{col['id']}").status_code == 204


def test_many_uploads_build_the_index_once(env, monkeypatch):
    from trusttutor.ingest import indexer
    calls = []
    real = indexer.rebuild_index
    monkeypatch.setattr(indexer, "rebuild_index", lambda cid: calls.append(cid) or real(cid))
    with TestClient(app) as client:
        col = client.post("/api/collections", json={"name": "Batch"}).json()
        for i in range(4):
            r = client.post(f"/api/collections/{col['id']}/documents",
                            files={"file": (f"part{i}.md", (OS_NOTES + f"\n\nPart {i} extra line here.").encode(), "text/markdown")},
                            data={"doc_type": "textbook"})
            assert r.status_code == 202 and not r.json()["duplicate"]
        ingest_queue.wait()
        docs = client.get(f"/api/collections/{col['id']}/documents").json()
        assert [d["status"] for d in docs] == ["ready"] * 4
        assert 1 <= len(calls) <= 4 and calls[-1] == col["id"]  # rebuilt when the last file is done
        env["llm"].reply = "Paging maps pages to frames using a page table [S1]."
        ans = client.post("/api/ask", json={"collection_id": col["id"], "question": "What is paging?"}).json()
        assert ans["verdict"] == "answered"

import json

from fastapi.testclient import TestClient

from api.main import app
from trusttutor.ingest import queue as ingest_queue
from trusttutor.ingest.indexer import ingest_file
from trusttutor.learn import quiz as quiz_mod
from trusttutor.learn import teach as teach_mod
from trusttutor.learn import topics as topics_mod
from trusttutor.store import db

PLAN = {"concepts": [
    {"name": "Paging", "summary": "Paging divides the logical address space into fixed-size pages.", "sources": ["S1"]},
    {"name": "Page table", "summary": "The page table maps each page number to a frame number.", "sources": ["S1"]},
]}

QUIZ = {"questions": [
    {"concept": "Page table", "type": "mcq", "question": "What does the page table map?",
     "options": ["page number to frame number", "segment to base", "process to CPU", "file to disk"],
     "answer_index": 0, "fact": "The page table maps each page number to a frame number.",
     "source": "S1", "explanation": "That is its job."},
    {"concept": "Paging", "type": "mcq", "question": "Who invented paging?",
     "options": ["Atlas team", "Unix team", "Multics team", "IBM"], "answer_index": 0,
     "fact": "Paging was invented by the Atlas team in Manchester in 1962.", "source": "S1",
     "explanation": "History."},  # not in the notes -> must be dropped
    {"concept": "Paging", "type": "short", "question": "How does paging divide memory?",
     "answer": "Into fixed-size pages, with physical memory in frames of the same size.",
     "fact": "Paging divides the logical address space into fixed-size blocks called pages.",
     "source": "S1", "explanation": "Definition."},
    {"type": "mcq", "question": "Bad one", "options": ["a", "b"], "answer_index": 0, "fact": "x", "source": "S1"},
]}


def _router(env, outline=None):
    seen = {"teach_prompt": None}

    def reply(system, prompt, temperature, max_tokens):
        env["llm"].calls += 1
        if system == topics_mod.OUTLINE_SYSTEM:
            if outline is not None:
                return outline
            did = int(prompt.split("DOCUMENT ")[1].split(":")[0])
            return json.dumps({"documents": [{"document_id": did, "units": [
                {"title": "Unit 3: Memory Management", "topics": [{"title": "Paging and page tables", "first_page": 1, "last_page": 1}]},
                {"title": "Empty unit", "topics": [{"title": "Nothing here", "first_page": 7, "last_page": 9}]}]}]})
        if system == teach_mod.PLAN_SYSTEM:
            return json.dumps(PLAN)
        if system == quiz_mod.QUIZ_SYSTEM:
            return "```json\n" + json.dumps(QUIZ) + "\n```"
        if system == quiz_mod.GRADE_SYSTEM:
            return "PARTIAL\nYou missed that frames have the same size."
        if system == teach_mod.TEACH_SYSTEM:
            seen["teach_prompt"] = prompt
            return ("## Overview\nPaging divides the logical address space into fixed-size pages [S1].\n"
                    "## 1. Paging\nPaging divides the logical address space into fixed-size pages [S1].\n"
                    "Paging was invented by Atlas engineers in Manchester [S1].\n"
                    "## 2. Page table\nThe page table maps each page number to a frame number [S1].\n"
                    "## Recap\n- Paging avoids external fragmentation [S1].")
        return "{}"
    env["llm"]._call = reply
    return seen


def test_topic_map_from_llm_outline(env, notes_file):
    col = db.create_collection("Learn")
    ingest_file(col["id"], notes_file)
    _router(env)
    units = topics_mod.topic_map(col["id"])
    assert [u["title"] for u in units] == ["Unit 3: Memory Management"]  # empty unit dropped
    t = units[0]["topics"][0]
    assert t["title"] == "Paging and page tables" and t["pages"] == [1, 1]
    assert len(t["chunk_ids"]) == len(db.collection_chunks(col["id"]))
    assert units[0]["source"] == "outline" and t["mastery"] is None


def test_topic_map_falls_back_to_headings(env, notes_file):
    col = db.create_collection("Learn1")
    ingest_file(col["id"], notes_file)
    _router(env, outline="sorry, no JSON")
    units = topics_mod.topic_map(col["id"])
    assert units[0]["source"] == "headings" and units[0]["title"] == "Unit 3: Memory Management"
    titles = [t["title"] for t in units[0]["topics"]]
    assert titles[0] == "Paging" and "Segmentation" in titles


def test_topic_keys_stay_valid_when_llm_fails_then_recovers(env, notes_file):
    """Bug seen on the real app: the outline call failed while the map was shown (headings used),
    then worked when Teach me looked the topic up, so the clicked topic "was not found"."""
    from trusttutor.llm.base import LLMError
    col = db.create_collection("Learn flaky")
    ingest_file(col["id"], notes_file)
    _router(env)
    good = env["llm"]._call
    def down(system, prompt, temperature, max_tokens):
        if system == topics_mod.OUTLINE_SYSTEM:
            raise LLMError("gemini HTTP 429: quota")
        return good(system, prompt, temperature, max_tokens)
    env["llm"]._call = down
    shown = topics_mod.topic_map(col["id"], retry_incomplete=True)
    assert shown[0]["source"] == "headings"
    key = shown[0]["topics"][0]["key"]
    env["llm"]._call = good  # Gemini is back
    assert topics_mod.find(col["id"], key)["topic"]["key"] == key  # still the map the student saw
    again = topics_mod.topic_map(col["id"], retry_incomplete=True)  # next map load retries
    assert again[0]["source"] == "outline"
    assert topics_mod.topic_map(col["id"])[0]["source"] == "outline"  # and that one is kept


def test_teach_covers_the_plan(env, notes_file):
    col = db.create_collection("Learn2")
    ingest_file(col["id"], notes_file)
    seen = _router(env)
    key = topics_mod.topic_map(col["id"])[0]["topics"][0]["key"]
    res = teach_mod.teach(col["id"], key)
    assert res["verdict"] == "answered"
    assert "1. Paging" in seen["teach_prompt"] and "2. Page table" in seen["teach_prompt"]
    assert "Atlas" not in res["answer"] and res["removed_claims"]
    assert [c["covered"] for c in res["concepts"]] == [True, True]
    focused = teach_mod.teach(col["id"], key, revise=True, focus=["Page table"])
    assert [c["name"] for c in focused["concepts"]] == ["Page table"]


def test_quiz_follows_plan_drops_unbacked_and_records_score(env, notes_file):
    col = db.create_collection("Learn3")
    ingest_file(col["id"], notes_file)
    _router(env)
    key = topics_mod.topic_map(col["id"])[0]["topics"][0]["key"]
    q = quiz_mod.make_quiz(col["id"], key)
    assert q["concepts"] == ["Paging", "Page table"]
    assert [x["question"] for x in q["questions"]] == ["What does the page table map?", "How does paging divide memory?"]
    assert q["dropped_unverified"] == 1
    assert "answer_index" not in q["questions"][0] and len(q["questions"][0]["options"]) == 4

    stored = db.get_quiz(q["quiz_id"])["questions"][0]
    wrong = (stored["answer_index"] + 1) % 4
    res = quiz_mod.grade(q["quiz_id"], [wrong, "pages of fixed size"])
    assert [r["mark"] for r in res["results"]] == ["WRONG", "PARTIAL"]
    assert res["missed_concepts"] == ["Page table", "Paging"]
    assert res["results"][0]["source"]["filename"] == "os_notes.md"
    t = topics_mod.topic_map(col["id"])[0]["topics"][0]
    assert t["mastery"]["ratio"] == 0.25 and t["mastery"]["weak"]


def test_learn_api(env, notes_file):
    _router(env)
    with TestClient(app) as client:
        col = client.post("/api/collections", json={"name": "Learn API"}).json()
        client.post(f"/api/collections/{col['id']}/documents",
                    files={"file": ("os_notes.md", notes_file.read_bytes(), "text/markdown")})
        ingest_queue.wait()
        units = client.get(f"/api/collections/{col['id']}/topics").json()
        key = units[0]["topics"][0]["key"]
        lesson = client.post("/api/learn/teach", json={"collection_id": col["id"], "topic_key": key}).json()
        assert lesson["verdict"] == "answered" and len(lesson["concepts"]) == 2
        assert lesson["coverage"]["complete"] is True
        saved = client.get("/api/learn/saved", params={"collection_id": col["id"], "topic_key": key}).json()
        assert saved["last"] == "lesson" and saved["lesson"]["title"] == lesson["title"] and saved["quiz"] is None
        quiz = client.post("/api/learn/quiz", json={"collection_id": col["id"], "topic_key": key})
        assert quiz.status_code == 200, quiz.text
        res = client.post(f"/api/learn/quiz/{quiz.json()['quiz_id']}/submit", json={"answers": [0, "pages"]}).json()
        assert res["total"] == 2
        saved = client.get("/api/learn/saved", params={"collection_id": col["id"], "topic_key": key}).json()
        assert saved["last"] == "result" and saved["lesson"] and saved["quiz"] and saved["result"]["total"] == 2
        assert client.post("/api/learn/teach", json={"collection_id": col["id"], "topic_key": "nope"}).status_code == 404
        unit_teach = client.post("/api/learn/teach", json={"collection_id": col["id"], "topic_key": units[0]["key"]})
        assert unit_teach.status_code == 400 and unit_teach.json()["detail"]["code"] == "pick_topic"
        gone = client.post("/api/learn/teach", json={"collection_id": col["id"], "topic_key": "nope"}).json()
        assert gone["detail"]["code"] == "topic_not_found"


def test_outline_retries_files_a_batch_reply_left_out(env, notes_file, tmp_path):
    col = db.create_collection("Learn batch")
    ingest_file(col["id"], notes_file)
    second = tmp_path / "more_notes.md"
    second.write_text(notes_file.read_text() + "\n\nExtra line so the file differs.\n")
    ingest_file(col["id"], second)
    prompts_seen = []

    def reply(system, prompt, temperature, max_tokens):
        if system != topics_mod.OUTLINE_SYSTEM:
            return "{}"
        prompts_seen.append(prompt)
        did = int(prompt.split("DOCUMENT ")[1].split(":")[0])  # answers for the first file only
        return json.dumps({"documents": [{"document_id": did, "units": [
            {"title": "Memory", "topics": [{"title": "Paging", "first_page": 1, "last_page": 1}]}]}]})
    env["llm"]._call = reply
    units = topics_mod.topic_map(col["id"])
    assert len(prompts_seen) == 2 and prompts_seen[1].startswith("1 documents")
    assert [u["source"] for u in units] == ["outline", "outline"]


def test_final_test_unlocks_after_every_topic_quiz(env, notes_file):
    col = db.create_collection("Learn final")
    ingest_file(col["id"], notes_file)
    _router(env, outline="no JSON")  # heading map: several topics
    topics = [t for u in topics_mod.topic_map(col["id"]) for t in u["topics"]]
    assert len(topics) >= 2
    st = quiz_mod.final_status(col["id"])
    assert st == {**st, "unlocked": False, "done": 0, "total": len(topics)}
    import pytest
    with pytest.raises(PermissionError):
        quiz_mod.make_final(col["id"])
    for t in topics:  # a finished quiz (any score) in every topic
        q = db.save_quiz(col["id"], t["key"], t["title"], [])
        db.save_attempt(db.get_quiz(q), 0.0, 2, [])
    assert quiz_mod.final_status(col["id"])["unlocked"]
    import re
    routed = env["llm"]._call
    def reply(system, prompt, temperature, max_tokens):
        if system != quiz_mod.QUIZ_SYSTEM:
            return routed(system, prompt, temperature, max_tokens)
        qs = []
        for n, body in re.findall(r"\[S(\d+)\] \([^)]*\)\n(.+?)(?=\n\n\[S|\Z)", prompt.split("Lesson plan:")[0], re.S):
            first = re.split(r"(?<=\.)\s", body.strip().replace("\n", " "))[0]
            qs.append({"concept": "c", "type": "short", "question": "Explain.", "answer": first, "fact": first,
                       "source": f"S{n}", "explanation": "From the notes."})
        return json.dumps({"questions": qs})
    env["llm"]._call = reply
    with TestClient(app) as client:
        res = client.post("/api/learn/final", json={"collection_id": col["id"]})
        assert res.status_code == 200, res.text
        final = res.json()
        assert final["topic_key"] == "final" and final["title"] == "Final test" and len(final["questions"]) >= 2
        graded = client.post(f"/api/learn/quiz/{final['quiz_id']}/submit", json={"answers": [0] * len(final["questions"])}).json()
        assert graded["topic_key"] == "final"
        st = client.get(f"/api/collections/{col['id']}/final").json()
        assert st["last"]["total"] == graded["total"]
        saved = client.get("/api/learn/saved", params={"collection_id": col["id"], "topic_key": "final"}).json()
        assert saved["last"] == "result"


def test_final_test_locked_via_api(env, notes_file):
    _router(env)
    with TestClient(app) as client:
        col = client.post("/api/collections", json={"name": "Final locked"}).json()
        client.post(f"/api/collections/{col['id']}/documents", files={"file": ("os_notes.md", notes_file.read_bytes())})
        ingest_queue.wait()
        res = client.post("/api/learn/final", json={"collection_id": col["id"]})
        assert res.status_code == 403 and res.json()["detail"]["code"] == "final_locked"

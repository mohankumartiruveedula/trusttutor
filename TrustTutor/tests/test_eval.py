import csv
import sys

from eval import run_eval
from eval.metrics import grounded_in_book
from trusttutor.ingest.indexer import ingest_file
from trusttutor.store import db


def test_grounded_in_book_counts_claims(env):
    passages = ["Paging divides the logical address space into fixed-size pages. Frames hold pages."]
    g = grounded_in_book("Paging divides the logical address space into fixed-size pages.\n"
                         "Bananas are an excellent source of potassium for athletes.", passages)
    assert g["checked"] == 2 and g["supported"] == 1


def test_same_doc_is_exact():
    assert run_eval.same_doc("cpu-sched.pdf", "cpu-sched")
    assert not run_eval.same_doc("cpu-sched-mlfq.pdf", "cpu-sched")


def test_run_eval_end_to_end(env, notes_file, tmp_path, monkeypatch):
    col = db.create_collection("OS eval")
    ingest_file(col["id"], notes_file)
    stem = notes_file.stem
    qfile = tmp_path / "q.csv"
    qfile.write_text(
        "id,question,answerable,gold_answer,gold_doc,gold_pages,split\n"
        f"a1,What is paging?,yes,Paging divides memory into fixed-size pages.,{stem},,test\n"
        "o1,Who won the cricket world cup in 2011?,no,,,,test\n", encoding="utf-8")
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path / "results")
    env["llm"].reply = "CORRECT\nPaging divides the logical address space into fixed-size pages [S1]."
    monkeypatch.setattr(sys, "argv", ["run_eval", "--collection", "OS eval", "--questions", str(qfile)])
    run_eval.main()
    out = tmp_path / "results"
    md = next(out.glob("*_summary.md")).read_text(encoding="utf-8")
    assert "C. TrustTutor" in md and "Off-syllabus correctly refused" in md
    with open(next(out.glob("*_trusttutor.csv")), encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["o1"]["verdict"] == "refused"
    assert rows["a1"]["correct"] == "CORRECT" and rows["a1"]["recall_at_5"] == "True"

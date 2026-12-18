from __future__ import annotations

from pathlib import Path

import pymupdf

from trusttutor.answer.pipeline import answer_question, extract_citations, is_not_found
from trusttutor.ingest.chunker import chunk_blocks
from trusttutor.ingest.indexer import ingest_file, remove_document
from trusttutor.ingest.readers import read_file
from trusttutor.retrieve.search import bm25_search, retrieve, rrf_fuse, vector_search
from trusttutor.store import db


# --- reading and chunking ------------------------------------------------------

def test_markdown_headings_become_heading_path(notes_file):
    blocks = read_file(notes_file)["blocks"]
    chunks = chunk_blocks(blocks, chunk_tokens=400)
    paths = [c["heading_path"] for c in chunks]
    assert "Unit 3: Memory Management > Paging" in paths
    assert "Unit 4: Deadlocks > Banker's algorithm" in paths
    # a chunk never mixes two sections
    assert all("Segmentation" not in c["text"] for c in chunks if c["heading_path"].endswith("Paging"))


def test_long_section_is_split_with_overlap():
    para = " ".join(f"Sentence number {i} talks about scheduling." for i in range(200))
    chunks = chunk_blocks([{"text": "Scheduling", "page": 1, "heading_level": 1},
                           {"text": para, "page": 2, "heading_level": 0}], chunk_tokens=100, overlap_tokens=20)
    assert len(chunks) > 3
    assert all(c["token_count"] <= 140 for c in chunks)
    # consecutive chunks share some words (overlap)
    a, b = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert set(a[-5:]) & set(b[:20])


def _make_pdf(path: Path) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "CPU Scheduling", fontsize=20)
    p1.insert_text((72, 110), "Round robin gives each process a fixed time quantum in turn.", fontsize=11)
    p1.insert_text((72, 126), "When the quantum expires the process goes to the back of the ready queue.", fontsize=11)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Deadlocks", fontsize=20)
    p2.insert_text((72, 110), "Circular wait is one of the four necessary conditions for a deadlock to occur.", fontsize=11)
    p2.insert_text((72, 126), "Ordering resources globally prevents circular wait and therefore deadlock.", fontsize=11)
    doc.save(str(path))


def test_pdf_reader_keeps_pages_and_headings(tmp_path):
    pdf = tmp_path / "os.pdf"
    _make_pdf(pdf)
    res = read_file(pdf)
    assert res["pages"] == 2
    headings = [b for b in res["blocks"] if b["heading_level"]]
    assert [h["text"] for h in headings] == ["CPU Scheduling", "Deadlocks"]
    chunks = chunk_blocks(res["blocks"])
    dl = [c for c in chunks if c["heading_path"] == "Deadlocks"][0]
    assert dl["page_start"] == 2 and "Circular wait" in dl["text"]


# --- indexing and retrieval ------------------------------------------------------

def test_ingest_dedup_and_search(env, notes_file):
    col = db.create_collection("OS")
    doc = ingest_file(col["id"], notes_file, doc_type="notes")
    assert doc["status"] == "ready" and doc["chunk_count"] >= 4
    again = ingest_file(col["id"], notes_file)
    assert again["id"] == doc["id"]  # same file is not ingested twice

    vec = vector_search(col["id"], "banker's algorithm safe state", 5)
    kw = bm25_search(col["id"], "banker's algorithm safe state", 5)
    assert vec and kw
    top = db.chunks_by_ids([kw[0]["chunk_id"]])[kw[0]["chunk_id"]]
    assert "Banker" in top["text"]

    fused = rrf_fuse([vec, kw])
    assert fused[0]["rrf_score"] >= fused[-1]["rrf_score"]

    r = retrieve(col["id"], "What is a page table?")
    assert "page table" in r["hits"][0]["chunk"]["text"].lower()


def test_rrf_prefers_items_high_in_both_lists():
    a = [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3}]
    b = [{"chunk_id": 2}, {"chunk_id": 4}, {"chunk_id": 1}]
    order = [h["chunk_id"] for h in rrf_fuse([a, b])]
    assert order[:2] == [2, 1]


def test_remove_document_empties_index(env, notes_file):
    col = db.create_collection("OS2")
    doc = ingest_file(col["id"], notes_file)
    remove_document(doc["id"])
    assert vector_search(col["id"], "paging", 5) == []
    assert db.collection_chunks(col["id"]) == []


# --- answer pipeline and refusal gates ---------------------------------------------

def test_answer_with_citation(env, notes_file):
    col = db.create_collection("OS3")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = "Paging divides the logical address space into fixed-size pages [S1]."
    res = answer_question(col["id"], "What is paging?", mode="trusttutor")
    assert res["verdict"] == "answered"
    assert res["citations"] and res["citations"][0]["tag"] == "S1"
    assert res["evidence"][0]["rerank_score"] is not None
    assert db.history(col["id"])[0]["verdict"] == "answered"


def test_gate1_refuses_off_syllabus_without_llm_call(env, notes_file):
    col = db.create_collection("OS4")
    ingest_file(col["id"], notes_file)
    calls = env["llm"].calls
    res = answer_question(col["id"], "Who won the cricket world cup in 2011?", mode="trusttutor")
    assert res["verdict"] == "refused" and res["refusal_gate"] == "low_retrieval_score"
    assert env["llm"].calls <= calls + 1  # at most the short query rewrite; no answer was written


def test_gate2_llm_not_found(env, notes_file):
    col = db.create_collection("OS5")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = "NOT_FOUND"
    res = answer_question(col["id"], "Explain paging page table frames", mode="trusttutor", use_cache=False)
    assert res["verdict"] == "refused" and res["refusal_gate"] == "llm_not_found"


def test_gate2_no_citations(env, notes_file):
    col = db.create_collection("OS6")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = "Paging is a memory scheme."
    res = answer_question(col["id"], "Explain paging page table frames", mode="trusttutor", use_cache=False)
    assert res["refusal_gate"] == "no_citations"


def test_basic_mode_never_refuses(env, notes_file):
    col = db.create_collection("OS7")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = "The 2011 world cup was won by India."
    res = answer_question(col["id"], "Who won the cricket world cup in 2011?", mode="basic", use_cache=False)
    assert res["verdict"] == "answered" and res["options"]["rerank"] is False


def test_llm_only_mode_needs_no_collection(env):
    env["llm"].reply = "An OS manages hardware."
    res = answer_question(None, "What is an OS?", mode="llm_only", use_cache=False)
    assert res["verdict"] == "answered" and res["evidence"] == []


def test_cache_avoids_second_call(env, notes_file):
    col = db.create_collection("OS8")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = "Paging uses pages [S1]."
    answer_question(col["id"], "What is paging?", mode="trusttutor")
    calls = env["llm"].calls
    res = answer_question(col["id"], "What is paging?", mode="trusttutor")
    assert env["llm"].calls == calls and res["cached"]


def test_citation_parsing():
    assert extract_citations("A [S1]. B [S3][S2]. C [S9].", 5) == [1, 3, 2]
    assert extract_citations("A [S1, S4].", 5) == [1, 4]
    assert is_not_found("NOT_FOUND") and is_not_found(" `NOT_FOUND.` ")
    assert not is_not_found("Paging is not found in segmentation [S1] because ...")


def test_pdf_headers_removed_and_chapter_number_joined(tmp_path):
    pdf = tmp_path / "ch.pdf"
    doc = pymupdf.open()
    for i in range(5):
        pg = doc.new_page()
        pg.insert_text((72, 30), "OPERATING SYSTEMS [VERSION 1.10]", fontsize=8)
        pg.insert_text((300, 800), str(i + 1), fontsize=8)
        if i == 0:
            pg.insert_text((72, 80), "10", fontsize=24)
            pg.insert_text((72, 110), "Multiprocessor Scheduling", fontsize=24)
        pg.insert_text((72, 150), f"Body text on page {i + 1} explains scheduling across several CPUs in detail.", fontsize=11)
        pg.insert_text((72, 166), "Each CPU keeps its own queue so that cache affinity is preserved for threads.", fontsize=11)
    doc.save(str(pdf))
    res = read_file(pdf)
    texts = " ".join(b["text"] for b in res["blocks"])
    assert "OPERATING SYSTEMS" not in texts
    heads = [b["text"] for b in res["blocks"] if b["heading_level"]]
    assert heads and heads[0].endswith("Multiprocessor Scheduling")
    assert not any(h.strip().isdigit() for h in heads)


def test_join_spans_adds_space_at_gap():
    from trusttutor.ingest.readers import _join_spans
    spans = [{"text": "18.4", "bbox": (0, 0, 20, 10)}, {"text": "Paging", "bbox": (25, 0, 60, 10)}]
    assert _join_spans(spans) == "18.4 Paging"
    tight = [{"text": "Pag", "bbox": (0, 0, 20, 10)}, {"text": "ing", "bbox": (20.2, 0, 40, 10)}]
    assert _join_spans(tight) == "Paging"


# --- gate 3: claim verification ----------------------------------------------------------

def test_split_claims_keeps_tags_and_skips_meta():
    from trusttutor.answer.verify import split_claims
    text = ("Paging uses fixed-size pages [S1]. The page table maps pages to frames [S1][S2].\n\n"
            "- Segmentation uses variable-size segments [S2].\nKey points:\n"
            "The sources do not mention inverted page tables.")
    claims = split_claims(text)
    assert [c["tags"] for c in claims] == [[1], [1, 2], [2], []]
    assert claims[-1]["meta"] and not claims[0]["meta"]
    assert "[S1]" not in claims[0]["text"]


def test_gate3_passes_supported_answer(env, notes_file):
    col = db.create_collection("V1")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = ("Paging divides the logical address space into fixed-size pages [S1]. "
                        "The page table maps each page number to a frame number [S1].")
    res = answer_question(col["id"], "What is paging and the page table?", use_cache=False)
    assert res["verdict"] == "answered"
    v = res["verification"]
    assert v["checked"] == 2 and v["supported"] == 2
    assert all(c["status"] == "supported" for c in v["claims"])


def test_gate3_refuses_mostly_invented_answer(env, notes_file):
    col = db.create_collection("V2")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = ("Paging was invented by Atlas engineers in Manchester during 1962 [S1]. "
                        "Modern CPUs ship huge hardware walkers for nested virtualization [S1]. "
                        "Paging divides memory into fixed-size pages and frames [S1].")
    res = answer_question(col["id"], "What is paging and the page table?", use_cache=False)
    assert res["verdict"] == "refused" and res["refusal_gate"] == "claims_unsupported"
    assert res["draft_answer"].startswith("Paging was invented")
    assert res["verification"]["supported"] == 1


def test_gate3_flags_single_unsupported_claim(env, notes_file):
    col = db.create_collection("V3")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = ("Paging divides the logical address space into fixed-size pages [S1]. "
                        "The page table maps each page number to a frame number [S1]. "
                        "Paging avoids external fragmentation [S1]. "
                        "Paging was invented by Atlas engineers in Manchester [S1].")
    res = answer_question(col["id"], "What is paging and the page table?", use_cache=False)
    assert res["verdict"] == "answered"
    statuses = [c["status"] for c in res["verification"]["claims"]]
    assert statuses == ["supported", "supported", "supported", "unsupported"]
    # trim policy: the unbacked sentence is removed, the rest is kept
    assert "Atlas" not in res["answer"] and "page table maps" in res["answer"]
    assert res["removed_claims"] == ["Paging was invented by Atlas engineers in Manchester."]
    assert res["draft_answer"] and "Atlas" in res["draft_answer"]


def test_gate3_trim_keeps_half_supported_answer(env, notes_file):
    col = db.create_collection("V3b")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = ("Paging divides the logical address space into fixed-size pages [S1].\n"
                        "- Paging was invented by Atlas engineers in Manchester [S1].")
    res = answer_question(col["id"], "What is paging?", use_cache=False)
    assert res["verdict"] == "answered"
    assert res["answer"] == "Paging divides the logical address space into fixed-size pages [S1]."
    assert res["citations"]


def test_gate3_refuse_policy_keeps_phase1_behaviour(env, notes_file, monkeypatch):
    from trusttutor.config import settings
    monkeypatch.setattr(settings, "verify_policy", "refuse")
    col = db.create_collection("V3c")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = ("Paging divides the logical address space into fixed-size pages [S1]. "
                        "Paging was invented by Atlas engineers in Manchester [S1].")
    res = answer_question(col["id"], "What is paging?", use_cache=False)
    assert res["verdict"] == "refused" and res["refusal_gate"] == "claims_unsupported"


def test_remove_claims_tidies_bullets_and_empty_headings():
    from trusttutor.answer.verify import remove_claims
    ans = ("## Definition\nPaging uses pages [S1].\n\n## History\n- Invented in 1962 [S1].\n\n"
           "Key points:\n- Frames hold pages [S1].\n- Atlas did it first [S2].")
    out = remove_claims(ans, ["Invented in 1962 [S1].", "Atlas did it first [S2]."])
    assert out == "## Definition\nPaging uses pages [S1].\n\nKey points:\n- Frames hold pages [S1]."


def test_basic_mode_skips_verification(env, notes_file):
    col = db.create_collection("V4")
    ingest_file(col["id"], notes_file)
    env["llm"].reply = "Paging was invented in Manchester during 1962 by engineers [S1]."
    res = answer_question(col["id"], "What is paging?", mode="basic", use_cache=False)
    assert res["verification"] is None and res["verdict"] == "answered"


def test_verifier_windows_cover_every_sentence_and_fix_ligatures():
    from trusttutor.answer.verify import _windows
    text = " ".join(f"Sentence {i} is here." for i in range(8)) + " The hardware ﬁrst checks the TLB."
    wins = _windows(text)
    assert any("first checks the TLB" in w for w in wins)
    for i in range(8):
        assert any(f"Sentence {i} " in w for w in wins)


def test_bm25_tokenizer_handles_ligatures():
    from trusttutor.retrieve.search import tokenize
    assert "first" in tokenize("The hardware ﬁrst checks")


def test_gate3_claim_merging_two_sources_is_checked_together(env, notes_file):
    """'X uses fixed-size pages and variable-size segments' needs both S1 and S2."""
    from trusttutor.answer.verify import verify_answer

    class StrictVerifier:
        name = "strict"

        def entailment(self, pairs):
            # supported only if every needed phrase is in the premise
            need = ["fixed-size blocks called pages", "variable-size logical units"]
            return [1.0 if all(n in p for n in need) else 0.0 for p, _ in pairs]

    from trusttutor import models
    models.set_verifier(StrictVerifier())
    hits = [{"chunk": {"text": "Paging divides the logical address space into fixed-size blocks called pages."}},
            {"chunk": {"text": "Segmentation divides a program into variable-size logical units called segments."}}]
    v = verify_answer("Memory can be split into fixed-size pages or variable-size segments [S1][S2].", hits)
    assert v["claims"][0]["status"] == "supported" and v["claims"][0]["best_source"] == "S1+S2"


def test_all_windows_adds_five_sentence_windows():
    from trusttutor.answer.verify import _all_windows
    text = " ".join(f"Sentence number {i} is here." for i in range(7))
    wins = _all_windows(text)
    assert sum(w.count(".") == 3 for w in wins) == 5 and sum(w.count(".") == 5 for w in wins) == 3


def test_join_lines_undoes_line_end_hyphenation():
    from trusttutor.ingest.readers import _join_lines
    vocab = {"requests", "hold-and-wait", "the"}
    assert _join_lines(["subsequent re-", "quests may fail"], vocab) == "subsequent requests may fail"
    assert _join_lines(["the hold-and-", "wait condition"], vocab) == "the hold-and-wait condition"
    assert _join_lines(["Cal-", "culate it"], vocab) == "Calculate it"
    assert _join_lines(["ends here.", "Next line"], vocab) == "ends here. Next line"


def test_abbreviation_is_expanded_before_gate1(env, tmp_path):
    from trusttutor.retrieve.expand import expand_abbreviations, keeps_subject
    notes = tmp_path / "dsa.md"
    notes.write_text("# Introduction\n\nData structures and algorithms are the study of organising data and "
                     "the step-by-step procedures that work on it. A Binary Search Tree (BST) keeps keys in order.\n")
    col = db.create_collection("DSA notes")
    ingest_file(col["id"], notes)
    assert expand_abbreviations(col["id"], "Tell me about DSA") == "Tell me about DSA (Data Structures and Algorithms)"
    assert expand_abbreviations(col["id"], "Insert into a BST") == "Insert into a BST (Binary Search Tree)"
    assert expand_abbreviations(col["id"], "What is a BST (Binary Search Tree)?") == "What is a BST (Binary Search Tree)?"
    assert keeps_subject("Tell me about DSA", "data structures and algorithms overview")
    assert not keeps_subject("Who won the cricket world cup in 2011?", "paging and page tables")
    res = answer_question(col["id"], "Tell me about DSA", mode="trusttutor")
    assert res["search_query"] == "Tell me about DSA (Data Structures and Algorithms)"

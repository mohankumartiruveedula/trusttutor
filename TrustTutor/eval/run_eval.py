"""Run the A / B / C comparison on the hand-written test set.

    python -m eval.run_eval --collection "Operating Systems"
    python -m eval.run_eval --collection "Operating Systems" --modes trusttutor --no-judge

questions.csv columns:
    id, question, answerable (yes/no), gold_answer, gold_doc (file name without .pdf),
    gold_pages (e.g. "12" or "12-13"), split (dev/test)

Systems: llm_only = A (no retrieval), basic = B (plain RAG), trusttutor = C (full pipeline).

Writes to eval/results/:
    <stamp>_<mode>.csv   one row per question (marks can be corrected by hand)
    <stamp>_summary.md   the comparison table for the slide
    <stamp>_summary.csv  the same table as CSV
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import SCORE, book_passages, grounded_in_book, judge_answer  # noqa: E402
from trusttutor.answer.pipeline import MODES, answer_question  # noqa: E402
from trusttutor.config import settings  # noqa: E402
from trusttutor.store import db  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.csv"
RESULTS = ROOT / "eval" / "results"
SYSTEM_NAMES = {"llm_only": "A. LLM only", "basic": "B. Basic RAG", "trusttutor": "C. TrustTutor"}


def parse_pages(s: str) -> set[int]:
    out: set[int] = set()
    for part in (s or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def same_doc(filename: str, gold_doc: str) -> bool:
    return Path(filename).stem.lower() == Path(gold_doc).stem.lower()


def hit_at_k(evidence: list[dict], gold_doc: str, gold_pages: set[int], k: int = 5) -> bool:
    for e in evidence[:k]:
        if gold_doc and not same_doc(e["filename"], gold_doc):
            continue
        if not gold_pages or set(range(e["page_start"], e["page_end"] + 1)) & gold_pages:
            return True
    return False


def pct(xs: list[float]) -> str:
    return f"{sum(xs) / len(xs):.0%}" if xs else "n/a"


def summarise(mode: str, rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    oos = [r for r in rows if not r["answerable"]]
    recall = [float(r["recall_at_5"]) for r in ans if r["recall_at_5"] != ""]
    acc = [SCORE[r["correct"]] if r["verdict"] != "refused" else 0.0
           for r in ans if r["correct"] in SCORE or r["verdict"] == "refused"]
    # grounded: share of all claims in answered (not refused) answerable questions the book supports
    checked = sum(r["_checked"] for r in ans if r["verdict"] != "refused")
    supported = sum(r["_supported"] for r in ans if r["verdict"] != "refused")
    # cached LLM replies take ~0 s, so latency only counts answers that called the LLM
    # (or were refused before the LLM, which is TrustTutor's real cost for those questions)
    lat = sorted(r["latency_ms"] for r in rows if not r["_cached"])
    return {
        "System": SYSTEM_NAMES.get(mode, mode),
        "Retrieval recall@5": pct(recall),
        "Answer accuracy": pct(acc),
        "Accuracy when it answers": pct([SCORE[r["correct"]] for r in ans
                                         if r["verdict"] != "refused" and r["correct"] in SCORE]),
        "Claims supported by textbook": f"{supported / checked:.0%}" if checked else "n/a",
        "Off-syllabus correctly refused": f"{sum(r['verdict'] == 'refused' for r in oos)}/{len(oos)}" if oos else "n/a",
        "Answers with sentences removed": (f"{sum(1 for r in ans if r['removed_sentences'])}/{len(ans)}"
                                          if mode == "trusttutor" else "n/a"),
        "Answerable wrongly refused": f"{sum(r['verdict'] == 'refused' for r in ans)}/{len(ans)}" if ans else "n/a",
        "Median latency (s)": f"{lat[len(lat) // 2] / 1000:.1f}" if lat else "cached (see first run)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True, help="collection name")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--split", default="test", help="dev, test or all")
    ap.add_argument("--questions", default=str(QUESTIONS))
    ap.add_argument("--verify-policy", choices=["trim", "refuse"], default=None,
                    help="gate 3 policy for TrustTutor (default: VERIFY_POLICY from .env, normally trim)")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM correctness marks (saves API calls)")
    args = ap.parse_args()

    if args.verify_policy:
        settings.verify_policy = args.verify_policy
    print(f"Gate 3 policy: {settings.verify_policy}")
    col = next((c for c in db.list_collections() if c["name"].lower() == args.collection.lower()), None)
    if not col:
        sys.exit(f"Collection '{args.collection}' not found.")
    with open(args.questions, newline="", encoding="utf-8") as f:
        qs = [r for r in csv.DictReader(f) if args.split == "all" or r.get("split", "test") == args.split]
    if not qs:
        sys.exit("No questions for that split.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")

    print("Fetching textbook passages for the grounding check ...")
    passages = {q["id"]: book_passages(col["id"], q["question"]) for q in qs}

    summary = []
    for mode in args.modes.split(","):
        rows = []
        t0 = time.time()
        for i, q in enumerate(qs, 1):
            res = answer_question(col["id"], q["question"], mode=mode, log=False)
            answerable = q["answerable"].strip().lower() in ("yes", "y", "1", "true")
            hit = hit_at_k(res["evidence"], q.get("gold_doc", ""), parse_pages(q.get("gold_pages", "")))
            refused = res["verdict"] == "refused"
            g = grounded_in_book(res["answer"], passages[q["id"]]) if not refused else {"checked": 0, "supported": 0}
            mark, reason = "", ""
            if answerable and not refused and not args.no_judge and q.get("gold_answer"):
                mark, reason = judge_answer(q["question"], q["gold_answer"], res["answer"])
            rows.append({
                "id": q["id"], "question": q["question"], "answerable": answerable,
                "verdict": res["verdict"], "refusal_gate": res["refusal_gate"] or "",
                "recall_at_5": hit if answerable and res["evidence"] else "",
                "top_score": f"{res['top_score']:.3f}" if res["top_score"] is not None else "",
                "claims_in_book": f"{g['supported']}/{g['checked']}" if not refused else "",
                "removed_sentences": len(res.get("removed_claims") or []),
                "cited": " ".join(f"{c['filename']}:{c['page_start']}" for c in res["citations"]),
                "correct": mark, "judge_reason": reason,
                "answer": res["answer"], "draft_answer": res.get("draft_answer") or "",
                "claim_check": " | ".join(f"{c['status']} {c['score']} {c['text'][:80]}"
                                          for c in (res.get("verification") or {}).get("claims", [])),
                "gold_answer": q.get("gold_answer", ""),
                "latency_ms": res["latency_ms"],
                "_cached": bool(res.get("cached")), "_checked": g["checked"], "_supported": g["supported"],
            })
            extra = f" {mark}" if mark else ""
            print(f"[{mode}] {i}/{len(qs)} {res['verdict']:<8}{extra:<9} {q['question'][:64]}")
        out = RESULTS / f"{stamp}_{mode}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if not k.startswith("_")], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        s = summarise(mode, rows)
        summary.append(s)
        print(f"\n=== {s['System']} ({len(rows)} questions, {time.time() - t0:.0f} s) -> {out}")
        for k, v in s.items():
            if k != "System":
                print(f"  {k:<32}: {v}")
        print()

    cols = list(summary[0].keys())
    with open(RESULTS / f"{stamp}_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)
    n_ans = sum(q["answerable"].strip().lower() in ("yes", "y", "1", "true") for q in qs)
    md = [f"Test set: {len(qs)} questions ({n_ans} answerable from the textbook, {len(qs) - n_ans} off-syllabus)", "",
          "| Metric | " + " | ".join(s["System"] for s in summary) + " |",
          "|---|" + "---|" * len(summary)]
    for c in cols[1:]:
        md.append(f"| {c} | " + " | ".join(s[c] for s in summary) + " |")
    (RESULTS / f"{stamp}_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved {RESULTS / (stamp + '_summary.md')}")


if __name__ == "__main__":
    main()

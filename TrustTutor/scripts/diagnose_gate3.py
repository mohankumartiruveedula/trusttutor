"""Show why Gate 3 refused some questions, claim by claim.

    python scripts\\diagnose_gate3.py "Operating Systems" q03 q04 q05 q10

Uses the cached LLM answers from the last evaluation run, so it makes no API calls
when the questions were already asked. For each claim it prints the entailment score
with the current 3-sentence windows, with 5-sentence windows, and against the whole
cited chunk, so we can see which change fixes a false refusal.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trusttutor.answer import verify  # noqa: E402
from trusttutor.answer.pipeline import Options, answer_question  # noqa: E402
from trusttutor.config import settings  # noqa: E402
from trusttutor.models import get_verifier  # noqa: E402
from trusttutor.retrieve.search import retrieve  # noqa: E402
from trusttutor.store import db  # noqa: E402


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    name, ids = sys.argv[1], set(sys.argv[2:])
    col = next(c for c in db.list_collections() if c["name"].lower() == name.lower())
    with open(ROOT / "eval" / "questions.csv", newline="", encoding="utf-8") as f:
        qs = [r for r in csv.DictReader(f) if r["id"] in ids]
    opts = Options.for_mode("trusttutor")
    for q in qs:
        res = answer_question(col["id"], q["question"], mode="trusttutor", log=False)
        print("=" * 100)
        print(f"{q['id']}  {q['question']}")
        print(f"verdict={res['verdict']} gate={res['refusal_gate']} cached_llm={res['cached']}")
        draft = res.get("draft_answer") or res["answer"]
        print("--- draft answer ---\n" + draft + "\n--- claims ---")
        hits = retrieve(col["id"], q["question"], hybrid=opts.hybrid, use_rerank=opts.rerank,
                        k=opts.k, top_n=opts.top_n)["hits"]
        v = res.get("verification") or verify.verify_answer(draft, hits)
        for c in v["claims"]:
            tags = [int(t[1:]) for t in c["tags"] if 1 <= int(t[1:]) <= len(hits)]
            w5 = [w for t in tags for w in verify._windows(hits[t - 1]["chunk"]["text"], size=5)]
            whole = [verify._norm(hits[t - 1]["chunk"]["text"]) for t in tags]
            claim = verify._norm(c["text"])
            s5 = max(get_verifier().entailment([(w, claim) for w in w5]), default=0.0)
            sw = max(get_verifier().entailment([(w, claim) for w in whole]), default=0.0)
            print(f"  [{c['status']:<11}] win3={c['score']}  win5={s5:.3f}  whole={sw:.3f}  {c['tags']}  {c['text'][:110]}")
            if c["status"] == "unsupported":
                print(f"      CLAIM: {claim}")
                w3 = [w for t in tags for w in verify._windows(hits[t - 1]["chunk"]["text"])]
                sc = get_verifier().entailment([(w, claim) for w in w3])
                for score, w in sorted(zip(sc, w3), reverse=True)[:2]:
                    print(f"      window {score:.3f}: {w[:600]}")
        print(f"supported {v['supported']}/{v['checked']} (refuses below {settings.verify_min_supported:.0%})")


if __name__ == "__main__":
    main()

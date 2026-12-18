"""Add files to a collection from the command line (handy for a whole folder).

    python scripts/ingest.py "Operating Systems" material/ostep --type textbook
    python scripts/ingest.py "Operating Systems" papers/os_2023.pdf --type past_paper --year 2023
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trusttutor.ingest.indexer import ingest_file, rebuild_index, remove_collection  # noqa: E402
import time  # noqa: E402
from trusttutor.ingest.readers import SUPPORTED  # noqa: E402
from trusttutor.store import db  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("collection")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--type", default="notes", choices=["syllabus", "notes", "textbook", "past_paper"])
    ap.add_argument("--year", type=int)
    ap.add_argument("--fresh", action="store_true",
                    help="delete the collection first and ingest everything again (after reader changes)")
    args = ap.parse_args()

    col = next((c for c in db.list_collections() if c["name"].lower() == args.collection.lower()), None)
    if col and args.fresh:
        remove_collection(col["id"])
        print(f"Deleted collection '{col['name']}' to rebuild it")
        col = None
    if not col:
        col = db.create_collection(args.collection)
        print(f"Created collection '{col['name']}'")

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    t0 = time.time()
    for f in files:
        try:
            d = ingest_file(col["id"], f, doc_type=args.type, year=args.year, rebuild=False)
            print(f"  {d['status']:<6} {f.name}: {d['pages']} pages, {d['chunk_count']} chunks")
        except Exception as e:
            print(f"  failed {f.name}: {e}")
    print("Building the search index ...")
    n = rebuild_index(col["id"])
    print(f"Done: {n} chunks indexed in '{col['name']}' in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()

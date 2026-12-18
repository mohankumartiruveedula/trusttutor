"""Download the Operating Systems test material (free OSTEP chapters).

    python scripts/download_ostep.py

Saves PDFs into material/ostep/. Upload that folder's files into a
collection called "Operating Systems" from the Library page (type: Textbook),
or run:  python scripts/ingest.py "Operating Systems" material/ostep --type textbook

Book: Operating Systems: Three Easy Pieces, Remzi H. and Andrea C. Arpaci-Dusseau,
free to read at https://pages.cs.wisc.edu/~remzi/OSTEP/
"""
from __future__ import annotations

from pathlib import Path

import httpx

BASE = "https://pages.cs.wisc.edu/~remzi/OSTEP/"
# Chapters that match a typical university OS syllabus.
CHAPTERS = [
    "intro", "cpu-intro", "cpu-api", "cpu-mechanisms", "cpu-sched", "cpu-sched-mlfq",
    "cpu-sched-lottery", "cpu-sched-multi", "vm-intro", "vm-api", "vm-mechanism",
    "vm-segmentation", "vm-freespace", "vm-paging", "vm-tlbs", "vm-smalltables",
    "vm-beyondphys", "vm-beyondphys-policy", "threads-intro", "threads-api",
    "threads-locks", "threads-cv", "threads-sema", "threads-bugs", "file-devices",
    "file-disks", "file-raid", "file-intro", "file-implementation",
]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "material" / "ostep"
    out.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for name in CHAPTERS:
            dest = out / f"{name}.pdf"
            if dest.exists():
                ok += 1
                continue
            try:
                r = client.get(f"{BASE}{name}.pdf")
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError("not a PDF")
                dest.write_bytes(r.content)
                ok += 1
                print(f"  saved {dest.name}")
            except Exception as e:
                failed.append(f"{name} ({e})")
    print(f"\n{ok} chapters in {out}")
    if failed:
        print("Could not download:", ", ".join(failed))
        print(f"Check the chapter list at {BASE} and download those by hand if needed.")


if __name__ == "__main__":
    main()

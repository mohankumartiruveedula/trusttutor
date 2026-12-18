"""Check that everything TrustTutor needs works on this computer.

    python scripts/check_setup.py

It loads the embedder and re-ranker (downloading them the first time), shows
whether the GPU is used, and sends one tiny prompt to the configured LLM.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trusttutor.config import settings  # noqa: E402


def step(name, fn):
    t = time.time()
    try:
        out = fn()
        print(f"  OK   {name} ({time.time() - t:.1f} s){': ' + str(out) if out else ''}")
        return True
    except Exception as e:  # show the reason and continue with the next check
        print(f"  FAIL {name}: {e}")
        return False


def main() -> None:
    print("TrustTutor setup check\n")
    ok = True

    def torch_info():
        import torch
        if torch.cuda.is_available():
            return f"CUDA available, GPU = {torch.cuda.get_device_name(0)}"
        return "CUDA NOT available, running on CPU (install the CUDA build of torch for the GPU)"

    ok &= step("PyTorch", torch_info)

    def embed():
        from trusttutor.models import get_embedder
        e = get_embedder()
        v = e.embed_query("What is paging?")
        return f"{settings.embed_model} on {getattr(e, 'device', '?')}, dim {len(v)}"

    ok &= step("Embedding model", embed)

    def rerank():
        from trusttutor.models import get_reranker
        r = get_reranker()
        good, bad = r.score("What is paging?", [
            "Paging divides memory into fixed-size pages and frames.",
            "The cricket world cup final was played in Mumbai.",
        ])
        return f"relevant {good:.2f} vs irrelevant {bad:.2f}"

    ok &= step("Re-ranker", rerank)

    def verifier():
        from trusttutor.models import get_verifier
        v = get_verifier()
        yes, no = v.entailment([
            ("Paging divides memory into fixed-size pages and frames.", "Pages have a fixed size."),
            ("Paging divides memory into fixed-size pages and frames.", "Pages can have any size."),
        ])
        return f"{settings.verify_model}: supported {yes:.2f} vs contradicted {no:.2f}"

    ok &= step("Claim verifier (gate 3)", verifier)

    def ocr():
        import pytesseract
        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        return f"Tesseract {pytesseract.get_tesseract_version()}"

    if not step("Tesseract OCR (optional, for scanned PDFs)", ocr):
        print("       Scanned PDFs will be skipped until Tesseract is installed; typed PDFs work fine.")

    def llm():
        from trusttutor.llm.base import get_llm
        out = get_llm().generate("Reply with one word.", "Say OK.", use_cache=False, max_tokens=20)
        return f"{out.provider} / {out.model} replied: {out.text[:40]!r}"

    ok &= step(f"LLM ({settings.llm_provider})", llm)
    print("\nAll required checks passed." if ok else "\nSome checks failed; see the messages above.")


if __name__ == "__main__":
    main()

"""Read uploaded files into a list of text blocks that keep their page number.

Each block is a dict: {"text", "page", "heading_level"}. heading_level is 0
for normal text and 1..3 for headings (1 = biggest). PDF headings are found
from font size and boldness; Markdown headings from leading '#'.

Pages with almost no text (scans) are sent through Tesseract OCR when it is
installed.
"""
from __future__ import annotations

import io
import re
import unicodedata
from collections import Counter
from pathlib import Path

from trusttutor.config import settings

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


class ReadResult(dict):
    """{"blocks": [...], "pages": int, "ocr_pages": int}"""


def read_file(path: str | Path) -> ReadResult:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext in {".txt", ".md", ".markdown"}:
        return read_text(path)
    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")


# --- plain text / markdown ---------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def read_text(path: Path) -> ReadResult:
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks: list[dict] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            text = " ".join(s.strip() for s in para).strip()
            if text:
                blocks.append({"text": text, "page": 1, "heading_level": 0})
            para.clear()

    for line in raw.splitlines():
        m = _MD_HEADING.match(line.strip())
        if m:
            flush()
            blocks.append({"text": m.group(2).strip(), "page": 1, "heading_level": min(len(m.group(1)), 3)})
        elif not line.strip():
            flush()
        else:
            para.append(line)
    flush()
    return ReadResult(blocks=blocks, pages=1, ocr_pages=0)


# --- PDF ---------------------------------------------------------------------

def _ocr_page(page) -> str:
    """OCR one PyMuPDF page with Tesseract. Returns '' if OCR is unavailable."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    try:
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img)
    except Exception:  # tesseract binary missing or failed
        return ""


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures: "ﬁrst" -> "first"
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _join_spans(spans: list[dict]) -> str:
    """Join the spans of one line, adding a space where the PDF leaves a visual gap
    (otherwise "18.4" + "Paging" becomes "18.4Paging")."""
    out = spans[0]["text"]
    for prev, cur in zip(spans, spans[1:]):
        gap = cur["bbox"][0] - prev["bbox"][2]
        if gap > 1.0 and not out.endswith(" ") and not cur["text"].startswith(" "):
            out += " "
        out += cur["text"]
    return out


_WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def _vocab(pages_lines: list[list[dict]]) -> set[str]:
    """Every word the document uses in one piece, lower-case, for _join_lines."""
    out: set[str] = set()
    for lines in pages_lines:
        for ln in lines:
            out.update(w.lower() for w in _WORD.findall(ln["text"].rstrip("-")))
    return out


def _join_lines(lines: list[str], vocab: set[str]) -> str:
    """Join the lines of a paragraph, undoing line-end hyphenation.

    Typeset books break words at line ends ("re-" / "quests"). Left as "re- quests",
    the word is lost to keyword search, embeddings and the claim checker. Rule: drop the
    hyphen when the joined word ("requests") appears elsewhere in the document, keep it
    when the hyphenated form ("hold-and-wait") does, otherwise drop it (most line-end
    hyphens in books are syllable breaks)."""
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = re.search(r"([A-Za-z]+(?:-[A-Za-z]+)*)-$", out)
        n = re.match(r"[a-z]+", line)
        if m and n:
            head, tail = m.group(1), n.group(0)
            joined, hyphened = (head + tail).lower(), f"{head}-{tail}".lower()
            keep = hyphened in vocab and joined not in vocab
            keep = keep or ("-" in head and joined.replace("-", "") not in vocab)
            out = out[:-1] + ("-" if keep else "") + line
        else:
            out = f"{out} {line}" if out else line
    return out


def _norm(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _repeated_lines(pages_lines: list[list[dict]]) -> set[str]:
    n = len(pages_lines)
    if n < 4:
        return set()
    seen: Counter = Counter()
    for lines in pages_lines:
        for key in {_norm(ln["text"]) for ln in lines if len(ln["text"].strip()) <= 80}:
            seen[key] += 1
    return {k for k, c in seen.items() if c >= 3 and c >= 0.3 * n}


def read_pdf(path: Path) -> ReadResult:
    import pymupdf  # PyMuPDF

    doc = pymupdf.open(str(path))
    # Pass 1: collect lines with their font size, to learn the body font size.
    pages_lines: list[list[dict]] = []
    size_counter: Counter = Counter()
    ocr_text: dict[int, str] = {}
    ocr_pages = 0
    for pno, page in enumerate(doc, start=1):
        lines: list[dict] = []
        plain = page.get_text("text") or ""
        if len(plain.strip()) < settings.ocr_min_chars:
            text = _ocr_page(page)
            if text.strip():
                ocr_pages += 1
                ocr_text[pno] = text
            pages_lines.append(lines)
            continue
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:  # 0 = text block
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                text = _join_spans(spans)
                size = max(s["size"] for s in spans)
                bold = all((s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower() for s in spans)
                lines.append({"text": text, "size": round(size, 1), "bold": bold, "block": id(block)})
                size_counter[round(size, 1)] += len(text)
        pages_lines.append(lines)

    # Running headers/footers ("OPERATING SYSTEMS [VERSION 1.10]", page numbers) repeat on
    # many pages; they are noise in chunks, so drop short lines that repeat a lot.
    # Lines in a big font are kept even if they repeat: the chapter title ("Scheduling:
    # Introduction", 14 pt on page 1) is also the small running header on later pages.
    body_guess = size_counter.most_common(1)[0][0] if size_counter else 10.0
    repeated = _repeated_lines(pages_lines)
    if repeated:
        pages_lines = [[ln for ln in lines if _norm(ln["text"]) not in repeated or ln["size"] >= body_guess * 1.15]
                       for lines in pages_lines]

    vocab = _vocab(pages_lines)
    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0
    # Heading sizes: noticeably bigger than body text, biggest = level 1.
    heading_sizes = sorted({s for s in size_counter if s >= body_size * 1.15}, reverse=True)
    level_of = {s: min(i + 1, 3) for i, s in enumerate(heading_sizes)}

    blocks: list[dict] = []
    for pno, lines in enumerate(pages_lines, start=1):
        if pno in ocr_text:
            for para in re.split(r"\n\s*\n", ocr_text[pno]):
                t = _clean(para)
                if t:
                    blocks.append({"text": t, "page": pno, "heading_level": 0})
            continue
        current: list[str] = []
        current_block = None

        def flush() -> None:
            if current:
                t = _clean(_join_lines(current, vocab))
                if t:
                    blocks.append({"text": t, "page": pno, "heading_level": 0})
                current.clear()

        for ln in lines:
            text = ln["text"].strip()
            short = len(text) <= 120 and not text.endswith((".", ",", ";"))
            level = 0
            # figure labels in a big font ("VPN", "offset") are not headings
            label_like = bool(re.fullmatch(r"[a-z].*|\S{1,4}", text)) and not re.match(r"\d", text)
            if ln["size"] in level_of and short and not label_like:
                level = level_of[ln["size"]]
            elif ln["bold"] and short and ln["size"] >= body_size and re.match(r"^(\d+(\.\d+)*|[A-Z]|unit|chapter)\b", text, re.I):
                level = 3
            if level:
                flush()
                prev = blocks[-1] if blocks else None
                # A chapter number set on its own line ("10") joins the title that follows it.
                # ...and so does a title set on two lines ("8 Scheduling:" / "The Multi-Level
                # Feedback Queue", or "... Disks" / "(RAIDs)").
                two_line = prev and prev["heading_level"] and prev["page"] == pno and prev["heading_level"] <= level and (
                    prev["text"].endswith(":") or _clean(text).startswith("("))
                if two_line:
                    prev["text"] = f"{prev['text']} {_clean(text)}"
                elif prev and prev["heading_level"] and re.fullmatch(r"\d+(\.\d+)*", prev["text"]) and prev["page"] == pno:
                    prev["text"] = f"{prev['text']} {_clean(text)}"
                    prev["heading_level"] = min(prev["heading_level"], level)
                else:
                    blocks.append({"text": _clean(text), "page": pno, "heading_level": level})
                current_block = None
                continue
            if current_block is not None and ln["block"] != current_block:
                flush()
            current_block = ln["block"]
            # join hyphenated line breaks
            if current and current[-1].endswith("-") and text[:1].islower():
                current[-1] = current[-1][:-1] + text
            else:
                current.append(text)
        flush()

    n_pages = doc.page_count
    doc.close()
    return ReadResult(blocks=blocks, pages=n_pages, ocr_pages=ocr_pages)

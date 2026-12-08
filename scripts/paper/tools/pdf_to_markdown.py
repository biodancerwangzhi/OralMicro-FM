#!/usr/bin/env python3
"""Extract text (and simple tables) from PDFs into readable Markdown.

Usage:
    python3 scripts/pdf_to_markdown.py [PDF_DIR] [-o OUT_DIR] [--overwrite]

Defaults: PDF_DIR = refs/papers, OUT_DIR = PDF_DIR (i.e. .md next to each .pdf).

Design notes
------------
* Reading order: pages are split into columns when a wide empty vertical band
  exists in the middle, so two-column layouts are not interleaved.
* Headings are inferred from font size / weight relative to the dominant body
  size on that page; nothing is guessed beyond that.
* Raster tables found by PyMuPDF's detector are rendered as Markdown pipe
  tables and removed from the flowing text.
* Repeated page furniture (running heads, DOI stamps, page numbers) is dropped.
* PDFs with no text layer (scanned images) are reported, not silently skipped.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import pymupdf  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    try:
        import fitz as pymupdf  # older PyMuPDF
    except ImportError:
        sys.exit("PyMuPDF is required: pip install pymupdf")

LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
    "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st", "­": "",
}

# Lines that are page furniture rather than content.
FURNITURE = re.compile(
    r"""^(
        \d{1,4}                                                     # bare page number
      | .{0,80}Powered\s+by\s+TCPDF.*
      | .{0,80}Downloaded\s+from\s+https?://\S+.*                 # publisher stamp
      | .{0,80}See\s+the\s+Terms\s+and\s+Conditions.*
      | .{0,80}on\s+Wiley\s+Online\s+Library\s+for\s+rules\s+of\s+use.*
      | .{0,80}was\s+not\s+certified\s+by\s+peer\s+review.*        # bioRxiv banner
      | .{0,80}The\s+copyright\s+holder\s+for\s+this\s+preprint.*
      | .{0,80}CC-?BY(-\w+)?\s+\d[\d.]*\s+International\s+license.*
      | .{0,80}available\s+under\s+a\s+CC-?BY.*
      | .{0,80}doi\.org/10\.\d{4,9}/\S+\s*$
      | .{0,80}This\s+(work|article)\s+is\s+licensed\s+under.*
      | .{0,80}Downloaded\s+from\s+\S+\s+by\s+\S+\s+on\s+.*        # OUP stamp
      | [\s•·*\-=.·]{4,}                                  # decorative rules
      | .{0,40}Powered\s+by\s+\S+.*
    )$""",
    re.X | re.I,
)


def clean_inline(text: str) -> str:
    for src, dst in LIGATURES.items():
        text = text.replace(src, dst)
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def strip_leading_line_numbers(text: str) -> str:
    """Drop margin line numbers from LaTeX drafts and decorative bullet rules."""
    lines = []
    for ln in text.split("\n"):
        if re.fullmatch(r"[\s\d]{1,40}", ln):  # "162" or "000 001"
            continue
        ln = re.sub(r"^(?:[•·‣●*=\-–—]\s*){3,}", "", ln)
        if ln.strip():
            lines.append(ln)
    return "\n".join(lines)


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines, undoing end-of-line hyphenation."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if not out:
            out = ln
            continue
        if out.endswith("-") and not out.endswith(("--", "—", "–")):
            # "micro-\nbiome" -> "microbiome"; keep the hyphen if the next part
            # starts upper-case or a digit ("COVID-\n19" style is rare, keep hyphen)
            if ln[0].islower():
                out = out[:-1] + ln
                continue
            out = out + ln
            continue
        if out.endswith(("—", "–")):
            out += ln
            continue
        out += " " + ln
    return out


def block_text(block: dict) -> str:
    lines = []
    for line in block.get("lines", []):
        piece = "".join(span["text"] for span in line.get("spans", []))
        lines.append(piece)
    return join_lines(lines)


def block_font_stats(block: dict) -> tuple[float, bool, int]:
    sizes: Counter = Counter()
    bold_chars = 0
    total = 0
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            txt = span["text"]
            n = len(txt.strip())
            if n == 0:
                continue
            sizes[round(span["size"], 1)] += n
            total += n
            name = span["font"].lower()
            if (span.get("flags", 0) & 16) or "bold" in name or "medi" in name:
                bold_chars += n
    if not sizes:
        return (0.0, False, 0)
    size = sizes.most_common(1)[0][0]
    return (size, total > 0 and bold_chars / total >= 0.6, total)


def body_size(page_dict: dict) -> float:
    sizes: Counter = Counter()
    for block in page_dict["blocks"]:
        if block.get("type") != 0:
            continue
        _, _, n = block_font_stats(block)
        if n < 20:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                if len(span["text"].strip()) >= 5:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    if not sizes:
        return 10.0
    return sizes.most_common(1)[0][0]


def column_split(blocks: list[dict], width: float) -> float | None:
    """Return an x coordinate splitting a two-column page, or None."""
    if len(blocks) < 4:
        return None
    lo, hi = int(width * 0.30), int(width * 0.70)
    occupancy = [0] * (hi + 2)
    for b in blocks:
        x0, x1 = b["bbox"][0], b["bbox"][2]
        for x in range(max(lo, int(x0)), min(hi, int(x1)) + 1):
            occupancy[x - lo] += 1
    best_start, best_len, cur_start = None, 0, None
    for i, occ in enumerate(occupancy):
        if occ == 0:
            if cur_start is None:
                cur_start = i
        else:
            if cur_start is not None:
                if i - cur_start > best_len:
                    best_start, best_len = cur_start, i - cur_start
                cur_start = None
    if cur_start is not None and len(occupancy) - cur_start > best_len:
        best_start, best_len = cur_start, len(occupancy) - cur_start
    if best_len < 14:
        return None
    split = lo + best_start + best_len / 2
    left = sum(1 for b in blocks if b["bbox"][2] <= split)
    right = sum(1 for b in blocks if b["bbox"][0] >= split)
    if left >= 2 and right >= 2:
        return split
    return None


def rows_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[clean_inline((cell or "").replace("\n", " ")).replace("|", "\\|")
             for cell in row] for row in rows]
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    header, rest = rows[0], rows[1:]
    if not any(header):
        return ""
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * ncol) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rest]
    return "\n".join(out)


def find_repeated_furniture(doc, max_pages: int = 200) -> set[str]:
    """Texts that appear on many pages near the edges are running heads/feet."""
    seen: Counter = Counter()
    pages = min(doc.page_count, max_pages)
    for i in range(pages):
        page = doc[i]
        h = page.rect.height
        page_dict = page.get_text("dict", sort=False)
        for block in page_dict["blocks"]:
            if block.get("type") != 0:
                continue
            y0, y1 = block["bbox"][1], block["bbox"][3]
            if y1 < h * 0.08 or y0 > h * 0.92:
                text = clean_inline(block_text(block))
                if text:
                    seen[text] += 1
    threshold = max(3, pages // 3)
    return {t for t, n in seen.items() if n >= threshold}


def convert_pdf(path: Path, out_dir: Path, overwrite: bool) -> tuple[Path | None, str]:
    doc = pymupdf.open(path)
    furniture = find_repeated_furniture(doc)

    # --- pass 1: gather page content -------------------------------------
    pages: list[list[tuple[int, float, str]]] = []  # (column, y, markdown)
    empty_pages = 0
    has_text = False
    title_candidates: list[tuple[float, str]] = []

    for pno in range(doc.page_count):
        page = doc[pno]
        body = body_size(page.get_text("dict", sort=False))

        # tables
        table_items: list[tuple[tuple[float, float, float, float], str]] = []
        table_rects: list[tuple[float, float, float, float]] = []
        try:
            found = page.find_tables()
        except Exception:
            found = None
        for tab in (found.tables if found else []):
            rect = tuple(tab.bbox)
            try:
                md = rows_to_markdown(tab.extract())
            except Exception:
                md = ""
            if not md or len(md.splitlines()) < 3:
                continue
            table_rects.append(rect)
            table_items.append((rect, md))

        def inside_table(bbox) -> bool:
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in table_rects)

        # text blocks
        page_dict = page.get_text("dict", sort=False)
        blocks = [b for b in page_dict["blocks"]
                  if b.get("type") == 0 and not inside_table(b["bbox"])]
        for b in blocks:
            b["_text"] = strip_leading_line_numbers(clean_inline(block_text(b)))
        blocks = [b for b in blocks if b["_text"]]
        if blocks:
            has_text = True
        else:
            empty_pages += 1
            pages.append([])
            continue

        split = column_split(blocks, page.rect.width)

        items: list[tuple[float, float, float, float, str]] = []
        for b in blocks:
            text = b["_text"]
            if text in furniture or FURNITURE.match(text) or len(text) < 2:
                continue
            size, bold, nchars = block_font_stats(b)
            words = len(text.split())
            is_heading = (
                nchars <= 220
                and words <= 24
                and not text.endswith((".", ",", ";"))
                and (size >= body * 1.10 or (bold and words <= 14))
                and re.search(r"[A-Za-z]", text)
            )
            # "1 INTRODUCTION" / "2.3 METHODS" written in caps
            if not is_heading and re.fullmatch(r"(?:\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+[A-Z][A-Z\s&:/,\-]{3,90}",
                                               text.replace("\n", " ").strip()):
                is_heading = True
            if is_heading:
                level = 2 if size >= body * 1.20 or bold else 3
                text = re.sub(r"\s*\n\s*", " ", text)
                if pno == 0 and words >= 3 and not text.lower().startswith(
                        ("abstract", "introduction", "review", "keywords")):
                    title_candidates.append((size, text))
                text = f"{'#' * level} {text}"
            x0, y0, x1, y1 = b["bbox"]
            items.append((x0, y0, x1, y1, text))

        for rect, md in table_items:
            items.append((rect[0], rect[1], rect[2], rect[3], md))

        pages.append(order_items(items, split))

    if not has_text:
        return None, "no text layer (scanned PDF) - needs OCR"

    words = sum(len(t.split()) for items in pages for _, _, t in items)
    if doc.page_count >= 3 and words < 200:
        return None, (f"only {words} words of text across {doc.page_count} pages "
                      f"(scanned PDF?) - needs OCR")

    # --- pass 2: assemble -------------------------------------------------
    title = (doc.metadata or {}).get("title", "").strip()
    looks_like_code = bool(re.search(r"\d{4,}\.\.\d{4,}", title)) or len(title.split()) < 3
    if not re.search(r"[A-Za-z]", title) or len(title) > 200 or looks_like_code:
        # fall back to the largest heading on page 1, then to the filename
        if title_candidates:
            top = max(title_candidates, key=lambda c: (c[0], -len(c[1])))
            title = top[1]
        else:
            title = path.stem

    # journal "type" kickers that get glued onto the title block
    title = re.sub(
        r"^(?:R\s?E\s?V\s?I\s?E\s?W|REVIEW|ORIGINAL\s+(?:RESEARCH|ARTICLE)|"
        r"RESEARCH\s+(?:ARTICLE|PAPER)|PERSPECTIVE)\s*[:.]?\s+",
        "", title, flags=re.I,
    ).strip() or path.stem

    pdf_meta = doc.metadata or {}
    meta = [f"- **Source PDF:** `{path.name}`"]
    for key, label in (("author", "Authors"), ("subject", "Subject")):
        val = clean_inline(pdf_meta.get(key) or "")
        if re.search(r"[A-Za-z0-9]", val) and len(val) <= 300:
            meta.append(f"- **{label}:** {val}")
    meta += [
        f"- **Pages:** {doc.page_count}",
        f"- **Extracted:** {_dt.date.today().isoformat()} (PyMuPDF)",
        "- **Note:** text and detected tables only; figures are not reproduced.",
    ]
    lines: list[str] = [f"# {title}", ""] + meta + [""]

    CONNECTORS = {"with", "of", "and", "the", "in", "for", "on", "a", "an", "to",
                  "by", "from", "at", "as", "vs", "versus", "into", "via"}

    def merge_split_headings(items: list[tuple[int, float, str]]) -> list[str]:
        """Glue headings that were split over two lines by the layout engine."""
        out: list[str] = []
        for _, _, text in items:
            if out and text.startswith("#") and out[-1].startswith("#"):
                prev = out[-1]
                prev_body = prev.lstrip("#").strip()
                last_word = re.sub(r"[^A-Za-z]", "", prev_body.split()[-1]).lower() if prev_body.split() else ""
                if last_word in CONNECTORS or prev_body.endswith("-"):
                    out[-1] = prev.rstrip() + " " + text.lstrip("#").strip()
                    continue
            out.append(text)
        return out

    for pno, items in enumerate(pages, start=1):
        if not items:
            continue
        lines.append(f"<!-- page {pno} -->")
        lines.append("")
        for text in merge_split_headings(items):
            lines.append(text)
            lines.append("")

    md = "\n".join(lines)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (path.stem + ".md")
    if out_path.exists() and not overwrite:
        return out_path, "exists, skipped (use --overwrite)"
    out_path.write_text(md, encoding="utf-8")
    return out_path, f"{len(md.split()):,} words"


def order_items(items: list[tuple[float, float, float, float, str]],
                split: float | None) -> list[tuple[int, float, str]]:
    """Sort page items into reading order.

    Items are (x0, y0, x1, y1, text). With a two-column split, full-width blocks
    (spanning the gutter) act as band separators: inside a band the left column
    is read top-to-bottom, then the right column.
    """
    if split is None:
        return [(0, y0, text) for _, y0, _, _, text in sorted(items, key=lambda t: (t[1], t[0]))]

    is_full = lambda t: t[0] < split - 6 and t[2] > split + 6
    full = sorted((t for t in items if is_full(t)), key=lambda t: t[1])
    narrow = [t for t in items if not is_full(t)]

    def emit(band: list[tuple[float, float, float, float, str]]) -> list[tuple[int, float, str]]:
        left = sorted((t for t in band if t[2] <= split), key=lambda t: (t[1], t[0]))
        right = sorted((t for t in band if t[2] > split), key=lambda t: (t[1], t[0]))
        return [(0, t[1], t[4]) for t in left] + [(1, t[1], t[4]) for t in right]

    out: list[tuple[int, float, str]] = []
    remaining = narrow
    for fb in full:
        band = [t for t in remaining if t[1] < fb[1]]
        remaining = [t for t in remaining if t[1] >= fb[1]]
        out += emit(band)
        out.append((0, fb[1], fb[4]))
    out += emit(remaining)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf_dir", nargs="?", default="refs/papers")
    ap.add_argument("-o", "--out-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out_dir) if args.out_dir else pdf_dir
    pdfs = sorted(p for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf")
    if not pdfs:
        sys.exit(f"no PDFs in {pdf_dir}")

    for pdf in pdfs:
        try:
            out, msg = convert_pdf(pdf, out_dir, args.overwrite)
        except Exception as exc:  # keep going on the rest
            print(f"[FAIL] {pdf.name}: {exc}")
            continue
        if out is None:
            print(f"[SKIP] {pdf.name}: {msg}")
        else:
            print(f"[OK]   {out} ({msg})")


if __name__ == "__main__":
    main()

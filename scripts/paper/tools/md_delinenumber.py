#!/usr/bin/env python3
"""Strip the per-line manuscript numbering that bioRxiv PDFs bake into the text,
and re-join the resulting one-line-per-paragraph fragments.

`pdf_to_markdown.py` keeps every source line, and on line-numbered submissions each
line ends with its number ("... influence host health, yet 16"). That produces one
Markdown paragraph per source line, which is unreadable.

This pass:
  * drops a trailing 1-4 digit number from every non-table line, but only when the
    numbers form a (roughly) increasing run — a real number at the end of a line
    ("... in 2025") is left alone;
  * joins the remaining lines back into paragraphs, breaking at headings, tables,
    page markers, list items, and after source lines that are clearly the last
    line of a paragraph (much shorter than the modal line width).

usage: python3 scripts/md_delinenumber.py FILE.md [FILE.md ...] [--inplace]
"""
import argparse
import re
import statistics

TRAIL = re.compile(r"^(.*?)\s+(\d{1,4})\s*$")
BREAK_PREFIX = ("#", "|", "<!--", "- ", "* ", "> ", "```")


def strip_numbers(lines):
    """Remove trailing line numbers. Returns new lines and how many were removed."""
    out, removed, last = [], 0, 0
    for ln in lines:
        s = ln.rstrip()
        if not s:
            out.append(s)
            continue
        if s.startswith(("#",)):
            # headings carry the number too ("## Abstract 15", sometimes mid-line when the
            # heading wrapped). Strip 1-4 digit tokens that cannot be real content.
            m = TRAIL.match(s)
            if m and int(m.group(2)) > last:
                last = int(m.group(2))
                s = m.group(1).rstrip()
                removed += 1
            if len(s) < 120:
                s = re.sub(r"\s+\b\d{2,4}\b(?=\s)", "", s).strip()
            out.append(s)
            continue
        if s.startswith(BREAK_PREFIX):
            out.append(s)
            continue
        m = TRAIL.match(s)
        if m and int(m.group(2)) > last and int(m.group(2)) - last < 200:
            last = int(m.group(2))
            out.append(m.group(1).rstrip())
            removed += 1
        else:
            out.append(s)
    return out, removed


def rejoin(lines):
    """Merge single-line paragraphs; break after short lines (end of a paragraph)."""
    # drop lines that carry control bytes (broken font glyphs in some PDFs)
    lines = [l for l in (re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", x) for x in lines)
             if l.strip()]
    body = [len(l) for l in lines if l and not l.startswith(BREAK_PREFIX)]
    width = statistics.median(body) if body else 80
    short = max(20, int(width * 0.82))      # a paragraph's last line is usually shorter

    out, buf = [], []

    def flush():
        if buf:
            out.append(" ".join(buf))
            buf.clear()

    for ln in lines:
        if not ln:
            continue
        if ln.startswith(BREAK_PREFIX):
            flush()
            out.append(ln)
            continue
        buf.append(ln)
        if len(ln) < short:
            flush()
    flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--inplace", action="store_true")
    a = ap.parse_args()
    for f in a.files:
        raw = open(f, encoding="utf-8").read().split("\n")
        lines, n = strip_numbers(raw)
        lines = rejoin(lines)
        text = "\n\n".join(lines) + "\n"
        text = re.sub(r"\n{3,}", "\n\n", text)
        out = f if a.inplace else re.sub(r"\.md$", ".clean.md", f)
        open(out, "w", encoding="utf-8").write(text)
        print(f"{f}: removed {n} line numbers -> {out} ({len(text):,} chars)")


if __name__ == "__main__":
    main()

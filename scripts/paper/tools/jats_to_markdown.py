#!/usr/bin/env python3
"""Convert a Europe PMC JATS XML full text into Markdown.

Used for papers whose PDF has no text layer (scanned images). The JATS record is
the publisher-deposited full text for the same DOI, so the wording matches the
PDF; only the layout differs.

Usage: jats_to_markdown.py <input.xml> <output.md> --title TITLE --source PDF_NAME
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import xml.etree.ElementTree as ET


def text_of(el) -> str:
    if el is None:
        return ""
    s = "".join(el.itertext())
    return re.sub(r"\s+", " ", s).strip()


def para_md(p) -> str:
    s = text_of(p)
    return s


def render_section(sec, level: int, out: list[str]) -> None:
    title = sec.find("title")
    label = sec.find("label")
    head = text_of(title)
    lab = text_of(label)
    if head:
        if lab and not head.startswith(lab):
            head = f"{lab} {head}"
        out.append(f"{'#' * min(level, 6)} {head.strip()}")
        out.append("")
    for child in sec:
        if child.tag == "sec":
            render_section(child, level + 1, out)
        elif child.tag == "p":
            out.append(para_md(child))
            out.append("")
        elif child.tag == "ref-list":
            for i, ref in enumerate(child.findall("ref"), start=1):
                entry = re.sub(r"^\d+\.\s*", "", text_of(ref))
                if entry:
                    out.append(f"{i}. {entry}")
            out.append("")
        elif child.tag == "list":
            for item in child.findall("list-item"):
                out.append(f"- {text_of(item)}")
            out.append("")
        elif child.tag == "fig":
            cap = text_of(child.find("caption"))
            lab = text_of(child.find("label"))
            if cap:
                out.append(f"> **{lab}** {cap}")
                out.append("")
        elif child.tag == "table-wrap":
            lab = text_of(child.find("label"))
            cap = text_of(child.find("caption"))
            if lab or cap:
                out.append(f"> **{lab}** {cap}".strip())
                out.append("")
            for tr in child.iter("tr"):
                cells = [text_of(td) for td in tr if td.tag in ("td", "th")]
                if any(cells):
                    out.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
            out.append("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("out")
    ap.add_argument("--title", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--doi", default="")
    args = ap.parse_args()

    root = ET.parse(args.xml).getroot()
    front = root.find("front")
    article_meta = front.find("article-meta")

    authors = []
    for contrib in article_meta.iter("contrib"):
        sn = contrib.find(".//surname")
        gn = contrib.find(".//given-names")
        if sn is not None:
            name = " ".join(x for x in (text_of(gn), text_of(sn)) if x)
            if name and name not in authors:
                authors.append(name)
    journal = text_of(front.find(".//journal-title"))
    year = ""
    for pd in article_meta.iter("pub-date"):
        y = pd.find("year")
        if y is not None and y.text:
            year = y.text.strip()
            break

    out: list[str] = [f"# {args.title}", ""]
    out.append(f"- **Source PDF:** `{args.source}` (scanned, no text layer)")
    if args.doi:
        out.append(f"- **DOI:** {args.doi}")
    if journal:
        out.append(f"- **Journal:** {journal} {year}".strip())
    if authors:
        out.append(f"- **Authors:** {', '.join(authors)}")
    out.append(f"- **Extracted:** {dt.date.today().isoformat()} "
               f"(text from the Europe PMC JATS deposit of the same article)")
    out.append("- **Note:** wording matches the PDF; figures are not reproduced.")
    out.append("")

    abstract = article_meta.find("abstract")
    if abstract is not None:
        paras = [text_of(p) for p in abstract.findall("p")] or [text_of(abstract)]
        paras[0] = re.sub(r"^(?:abstract|summary)\s*[:.]?\s*", "", paras[0], flags=re.I)
        out.append("## Abstract")
        out.append("")
        for para in paras:
            if para:
                out += [para, ""]

    body = root.find("body")
    if body is not None:
        for child in body:
            if child.tag == "sec":
                render_section(child, 2, out)
            elif child.tag == "p":
                out.append(para_md(child))
                out.append("")

    back = root.find("back")
    if back is not None:
        for ref_list in back.iter("ref-list"):
            title = ref_list.find("title")
            out += [f"## {text_of(title) or 'References'}", ""]
            for i, ref in enumerate(ref_list.findall("ref"), start=1):
                out.append(f"{i}. {text_of(ref)}")
            out.append("")

    md = "\n".join(out)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"wrote {args.out} ({len(md.split()):,} words)")


if __name__ == "__main__":
    main()

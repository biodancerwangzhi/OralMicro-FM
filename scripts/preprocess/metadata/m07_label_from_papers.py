#!/usr/bin/env python3
"""Per-sample group labels: the part that needs the papers (supplement to item 1).

Scope:  case_control / disease_only / intervention studies not covered by m05_label_samples.py that have PMC full text
        (--with-flagged also adds studies with label_samples coverage 0 and PMC full text)
Method: fetch full-text XML and supplementary files from Europe PMC (only xlsx/csv/tsv/txt/docx tables), find
        columns in supplementary tables that contain this study's sample IDs (accession, alias, title, run,
        sample-name attributes); give the paper highlights, matched tables and ENA attribute distribution to
        the LLM. The LLM returns two kinds of rules, applied by this script:
          text rules   same as label_samples: field + regex -> group
          table rules  in table k, match sample IDs by one column, then regex on another column -> group
        Table rules take precedence over text rules.

Output (data/preprocess/metadata/):
  sample_groups_paper.tsv   same columns as sample_groups.tsv, label_src = paper_table / paper_rule / paper_default
  paper_label_summary.tsv   one row per study
  pmc_cache/                full-text XML, supplementary zips
  llm_paper_cache/          one JSON per study
m06_build_sample_metadata.py lets sample_groups_paper.tsv override the same samples in sample_groups.tsv.

Usage:
  python scripts/preprocess/metadata/m07_label_from_papers.py --fetch-only          # download only first
  python scripts/preprocess/metadata/m07_label_from_papers.py --limit 5
  python scripts/preprocess/metadata/m07_label_from_papers.py --workers 4
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402
from m04_extract_study_info import call_llm, parse_json  # noqa: E402
from m05_label_samples import (GROUP_FIELDS, STATUSES, SUM_FIELDS, ask_fix, compile_rules,  # noqa: E402
                           describe_field, feedback, field_value, load_attrs, load_samples, read_tsv,
                           select_studies, summarize)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
PROMPT_VERSION = "v1"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
MAX_PAPER_CHARS = 40000     # 每篇正文最多字符
MAX_PAPERS = 3              # 每个 study 最多读几篇
MAX_SUPP_BYTES = 80 << 20   # 补充材料 zip 超过就跳过
MAX_TABLES = 4              # 给 LLM 的补充表数
MIN_HITS = 3                # 一列至少命中几个样本编号才算相关表
TABLE_EXT = (".xlsx", ".xlsm", ".csv", ".tsv", ".txt", ".docx")
ID_TAG_RE = re.compile(r"name|_id$|^id$| id$|alias|label|code|identifier", re.I)
csv.field_size_limit(sys.maxsize)

SYSTEM = ("You design sample-labelling rules for a human oral microbiome database. You are given one ENA "
          "study, its sample metadata, the linked paper(s) and supplementary tables that mention the samples. "
          "Write rules that assign every sample its group. Reply with one JSON object only.")

INSTRUCT = """Task: write rules that label each sample of this study, using the paper and supplementary tables.

Output JSON:
{
  "table_rules": [
    {"table": <table number T as shown>, "key_col": "<column letter whose cells equal a sample identifier>",
     "value_col": "<column letter holding the group>",
     "rules": [{"match": "<regex on value_col>", "status": "case|control|other", "condition": "...", "group": "..."}]}
  ],
  "rules": [
    {"field": "attr:<tag> | title | alias | description | runs | table:T<k>:<column letter>",
     "match": "<Python regex, re.search, case-insensitive>",
     "status": "case | control | other", "condition": "...", "group": "..."}
  ],
  "default": {"status": "unknown", "condition": "", "group": ""},
  "subject": null or {"field": "... (table:T<k>:<col> allowed)", "regex": "<one capture group>"},
  "timepoint": null or {"field": "...", "regex": "<one capture group>"},
  "evidence": "<where in the paper/table the grouping comes from>",
  "notes": "<one sentence, any doubt>"
}

Rules:
- A sample is matched to a table row when any of its identifiers (accession, alias, title, run accessions,
  sample-name attributes; compared ignoring case and punctuation) equals the key_col cell.
- Table rules are tried first, then text rules (first match wins), then default.
- "table:T<k>:<col>" as a field means: the value of that column in the row of table T<k> matched to the sample
  (via its best identifier column).
- ENA sample fields are title, alias, description; everything else is attr:<tag> exactly as listed below.
- status: case = has the disease/condition under study; control = healthy or reference group;
  other = third arm that is neither. Interventions where everyone has the disease: status=case, arm/time in group.
- condition: short lowercase English (e.g. periodontitis, healthy). group: the paper's own group name.
- Use the paper to decode ENA values (e.g. that prefix "P" means patient, or that samples 1-20 are controls
  when the paper says so and the sample names carry those numbers). Never guess from sample order alone.
- If the paper gives only group sizes and nothing links samples to groups, return no rules and a default
  that applies to all samples only if it is true for all (e.g. disease_only), else unknown.
"""


def http_get(url, stream=False, timeout=120, retries=4):
    for i in range(retries):
        try:
            r = requests.get(url, timeout=timeout, stream=stream)
            if r.status_code == 200:
                return r
            if r.status_code in (404, 400):
                return None
        except requests.RequestException:
            pass
        time.sleep(3 * 2 ** i)
    return None


def fetch_pmc(pmcid, cache):
    """下载全文 XML 和补充材料 zip 到 cache；返回 (xml_path|None, zip_path|None)。"""
    cache.mkdir(parents=True, exist_ok=True)
    xp, zp, mark = cache / f"{pmcid}.xml", cache / f"{pmcid}.zip", cache / f"{pmcid}.none"
    if not xp.exists() and not (mark.exists() and "xml" in mark.read_text()):
        r = http_get(f"{EPMC}/{pmcid}/fullTextXML")
        if r is not None and r.text.lstrip().startswith("<"):
            xp.write_text(r.text, encoding="utf-8")
        else:
            with open(mark, "a") as f:
                f.write("xml\n")
    if not zp.exists() and not (mark.exists() and "zip" in mark.read_text()):
        r = http_get(f"{EPMC}/{pmcid}/supplementaryFiles", stream=True, timeout=300)
        data, ok = bytearray(), r is not None
        if ok:
            for chunk in r.iter_content(1 << 20):
                data += chunk
                if len(data) > MAX_SUPP_BYTES:
                    ok = False
                    break
        if ok and data[:2] == b"PK":
            slim_zip(bytes(data), zp)
        else:
            with open(mark, "a") as f:
                f.write("zip\n")
    return (xp if xp.exists() else None), (zp if zp.exists() else None)


def slim_zip(data, zp):
    """只保留表格文件，图片等丢掉以省空间。"""
    try:
        src = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            if info.filename.lower().endswith(TABLE_EXT) and info.file_size <= 50 << 20:
                dst.writestr(info.filename, src.read(info))


def fetch_abstract(pmid, cache):
    p = cache / f"PMID{pmid}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8")
    r = http_get(f"{EPMC}/search?query=EXT_ID:{pmid}%20AND%20SRC:MED&resultType=core&format=json")
    txt = ""
    if r is not None:
        res = r.json().get("resultList", {}).get("result", [])
        if res:
            txt = f"{res[0].get('title', '')}\n{res[0].get('abstractText', '')}"
    p.write_text(txt, encoding="utf-8")
    return txt


# ---------------------------------------------------------------- 正文
DROP_SEC = re.compile(r'<(ref-list|ack|fn-group|back)\b.*?</\1>', re.S)


def xml_text(path):
    """全文 XML -> 纯文本（去掉参考文献、致谢；表格保留为制表符分隔的行）。"""
    s = DROP_SEC.sub(" ", path.read_text(encoding="utf-8", errors="replace"))
    s = re.sub(r"</(td|th)>", "\t", s)
    s = re.sub(r"</(tr|p|title|caption|label)>", "\n", s)
    s = re.sub(r"<(sec|table-wrap|fig)\b", r"\n\n<\1", s)
    s = unescape(re.sub(r"<[^>]+>", " ", s))
    s = re.sub(r"[  ]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s).strip()


def trim_paper(text, ids):
    """超长时优先保留：开头（标题摘要）、含方法/分组/样本编号的段落。"""
    if len(text) <= MAX_PAPER_CHARS:
        return text
    paras = text.split("\n\n")
    key = re.compile(r"method|subject|participant|patient|sample|group|control|healthy|enrol|recruit|"
                     r"inclusion|accession|PRJ|SRR|ERR|DRR|table", re.I)
    out, n = [], 0
    for i, p in enumerate(paras):
        hit = i < 8 or key.search(p) or any(x in p for x in ids)
        if hit and n + len(p) <= MAX_PAPER_CHARS:
            out.append(p)
            n += len(p)
    return "\n\n".join(out)


# ---------------------------------------------------------------- 补充表
def norm_id(v):
    v = str(v).strip().lower()
    if re.fullmatch(r"\d+\.0", v):
        v = v[:-2]
    return re.sub(r"[^0-9a-z]", "", v)


def read_tables(zp):
    """zip 内的表格文件 -> [(name, rows[list[str]])]。"""
    out = []
    try:
        z = zipfile.ZipFile(zp)
    except zipfile.BadZipFile:
        return out
    for info in z.infolist():
        name = info.filename
        low = name.lower()
        if not low.endswith(TABLE_EXT) or info.file_size > 50 << 20:
            continue
        try:
            data = z.read(info)
            if low.endswith((".xlsx", ".xlsm")):
                import openpyxl
                wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
                for ws in wb.worksheets:
                    rows = [["" if c is None else str(c) for c in r]
                            for r, _ in zip(ws.iter_rows(values_only=True), range(20000))]
                    out.append((f"{name}#{ws.title}", rows))
            elif low.endswith(".docx"):
                x = zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml").decode("utf-8", "replace")
                for k, tb in enumerate(re.findall(r"<w:tbl>.*?</w:tbl>", x, re.S)):
                    rows = [[unescape(re.sub(r"<[^>]+>", "", c)).strip()
                             for c in re.findall(r"<w:tc>.*?</w:tc>", tr, re.S)]
                            for tr in re.findall(r"<w:tr[ >].*?</w:tr>", tb, re.S)]
                    out.append((f"{name}#table{k + 1}", rows))
            else:
                txt = data.decode("utf-8", "replace")
                delim = "\t" if low.endswith((".tsv", ".txt")) or txt.count("\t") > txt.count(",") else ","
                rows = list(csv.reader(io.StringIO(txt), delimiter=delim))[:20000]
                out.append((name, rows))
        except Exception as e:  # noqa: BLE001 单个文件坏了跳过
            log(f"[warn] {zp.name}:{name}: {e!r}")
    return out


def col_letter(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def sample_ids(s, attrs, runs):
    ids = {s["sample_accession"], s.get("alias", ""), s.get("title", "")}
    ids.update(x for x in (s.get("secondary_ids") or "").replace(",", ";").split(";"))
    ids.update(runs.get(s["sample_accession"], []))
    for t, v in attrs.get(s["sample_accession"], {}).items():
        if ID_TAG_RE.search(t):
            ids.add(v)
    return {n for n in (norm_id(x) for x in ids if x) if n}


def match_tables(tables, samples, sid):
    """找出含样本编号的列。返回 [(name, rows, header_idx, {col: n_hit})]，按命中数排序。"""
    all_ids = {}
    for s in samples:
        for n in sid[s["sample_accession"]]:
            if len(n) >= 3:
                all_ids.setdefault(n, s["sample_accession"])
    found = []
    for name, rows in tables:
        hits = defaultdict(set)
        first = None
        for ri, r in enumerate(rows):
            for ci, c in enumerate(r):
                acc = all_ids.get(norm_id(c)) if c else None
                if acc:
                    hits[ci].add(acc)
                    first = ri if first is None else first
        hits = {c: len(v) for c, v in hits.items() if len(v) >= min(MIN_HITS, len(samples))}
        if hits:
            hdr = max((i for i in range(first) if sum(bool(x.strip()) for x in rows[i]) >= 2), default=None)
            found.append((name, rows, hdr, hits))
    found.sort(key=lambda x: -max(x[3].values()))
    return found[:MAX_TABLES]


def describe_table(k, name, rows, hdr, hits, n_samples):
    ncol = max(len(r) for r in rows)
    body = rows[hdr + 1:] if hdr is not None else rows
    lines = [f"[Table T{k}] {name}: {len(body)} data rows; identifier columns: "
             + ", ".join(f"{col_letter(c)} matches {n}/{n_samples} samples" for c, n in hits.items())]
    if hdr is not None:
        lines.append("  header: " + " | ".join(f"{col_letter(i)}={c[:40]}" for i, c in enumerate(rows[hdr]) if c))
    lines.append("  first rows:")
    lines += ["    " + " | ".join(c[:30] for c in r[:25]) for r in body[:5]]
    for ci in range(min(ncol, 60)):
        vals = Counter(r[ci].strip() for r in body if ci < len(r) and r[ci].strip())
        if 1 < len(vals) <= 15 and ci not in hits:
            lines.append(f"  col {col_letter(ci)} values: " + "; ".join(f"{v[:40]!r} x{n}" for v, n in vals.most_common()))
    return "\n".join(lines)


# ---------------------------------------------------------------- prompt 与规则执行
def build_prompt(info, st, samples, attrs, papers, tables):
    n = len(samples)
    desc = st.get("study_description") or st.get("description") or st.get("project_description") or ""
    lines = [f"Study {info['study_accession']} ({n} samples in ENA)",
             f"Title: {st.get('study_title') or info['study_title']}",
             f"ENA description: {desc[:2000]}",
             f"Design (extracted earlier): population={info['population']}; diseases={info['diseases']}; "
             f"exposures={info['exposures']}; longitudinal={info['longitudinal']}",
             f"Earlier hint: {info['case_label_hint']}", "", "ENA sample fields:"]
    for fld in ("title", "alias", "description", "runs"):
        d = describe_field(fld, [field_value(s, attrs, fld) for s in samples], n)
        if d:
            lines.append(d)
    tags = Counter(t for s in samples for t in attrs.get(s["sample_accession"], {}))
    for t, _ in sorted(tags.items(), key=lambda x: -x[1])[:40]:
        d = describe_field(f"attr:{t}", [attrs.get(s["sample_accession"], {}).get(t, "") for s in samples], n)
        if d:
            lines.append(d)
    lines += ["", "Supplementary tables containing sample identifiers:"]
    lines += [describe_table(k, *t, n) for k, t in enumerate(tables, 1)] or ["(none found)"]
    for title, text in papers:
        lines += ["", f"===== Paper: {title} =====", text]
    return INSTRUCT + "\n\n" + "\n".join(lines)


def col_index(letter):
    i = 0
    for ch in str(letter).strip().upper():
        i = i * 26 + ord(ch) - 64
    return i - 1


def table_no(t, tables):
    k = int(re.sub(r"\D", "", str(t)) or 0) - 1
    if not 0 <= k < len(tables):
        raise ValueError(f"table {t} out of range")
    return k


def table_index(tables, k, kc=None):
    """第 k 张表：规范化编号 -> 整行。kc 缺省用命中最多的编号列。"""
    _, rows, hdr, hits = tables[k]
    kc = max(hits, key=hits.get) if kc is None else kc
    index = {}
    for r in rows[(hdr + 1 if hdr is not None else 0):]:
        if kc < len(r) and r[kc].strip():
            index.setdefault(norm_id(r[kc]), r)
    return index


def make_getter(tables, attrs, sid):
    """返回 get(sample, field)，在 field_value 基础上支持 table:T<k>:<col>。"""
    idx = {}

    def get(s, field):
        m = re.fullmatch(r"\s*table:\s*T?(\d+)\s*:\s*([A-Za-z]+)\s*", field)
        if not m:
            return field_value(s, attrs, field)
        k = table_no(m.group(1), tables)
        if k not in idx:
            idx[k] = table_index(tables, k)
        row = next((idx[k][i] for i in sid[s["sample_accession"]] if i in idx[k]), None)
        c = col_index(m.group(2))
        return row[c] if row and c < len(row) else ""
    return get


def compile_table_rules(parsed, tables):
    out = []
    for tr in parsed.get("table_rules") or []:
        try:
            k = table_no(tr["table"], tables)
        except ValueError:   # 引用了不存在的表：丢掉这条表格规则，文本规则照用
            continue
        kc, vc = col_index(tr["key_col"]), col_index(tr["value_col"])
        index = {n: (r[vc] if vc < len(r) else "") for n, r in table_index(tables, k, kc).items()}
        rules = []
        for r in tr.get("rules") or []:
            st = str(r.get("status", "")).lower()
            if st not in STATUSES:
                raise ValueError(f"bad status {st!r}")
            rules.append((re.compile(r["match"], re.I), st, str(r.get("condition") or ""),
                          str(r.get("group") or "")))
        out.append((k, index, rules))
    return out


def apply_all(parsed, samples, attrs, tables, sid):
    rules, extra = compile_rules(parsed)
    trules = compile_table_rules(parsed, tables)
    get = make_getter(tables, attrs, sid)
    dflt = parsed.get("default") or {}
    d_st = str(dflt.get("status") or "unknown").lower()
    d_st = d_st if d_st in STATUSES else "unknown"
    out = []
    for s in samples:
        row = dict(status=d_st, condition=str(dflt.get("condition") or ""), group=str(dflt.get("group") or ""),
                   label_src="paper_default", label_rule="default")
        done = False
        for k, index, rr in trules:
            val = next((index[i] for i in sid[s["sample_accession"]] if i in index), None)
            if val is None:
                continue
            for j, (rx, st, cond, grp) in enumerate(rr):
                if rx.search(val):
                    row.update(status=st, condition=cond, group=grp, label_src="paper_table",
                               label_rule=f"T{k + 1}.{j}")
                    done = True
                    break
            if done:
                break
        if not done:
            for i, (fld, rx, st, cond, grp) in enumerate(rules):
                if rx.search(get(s, fld)):
                    row.update(status=st, condition=cond, group=grp, label_src="paper_rule", label_rule=str(i))
                    break
        for k, (fld, rx) in extra.items():
            m = rx.search(get(s, fld))
            row[f"{k}_raw"] = m.group(1) if m else ""
        out.append(row)
    return out


def process(acc, info, prompt, samples, attrs, tables, sid, model, cache_dir, refresh):
    parsed, status = ask(acc, prompt, model, cache_dir, refresh, tables)
    if not parsed:
        return None, status, None
    rows = apply_all(parsed, samples, attrs, tables, sid)
    fb = feedback(info, parsed, rows, samples, attrs)
    if fb:
        def validate(p):
            compile_rules(p)
            compile_table_rules(p, tables)
        p2 = ask_fix(cache_dir / f"{acc}.json", prompt, parsed, fb, model, validate, refresh, SYSTEM, 4000)
        if p2:
            parsed, rows, status = p2, apply_all(p2, samples, attrs, tables, sid), status + "+fix"
    return parsed, status, rows


def ask(acc, prompt, model, cache_dir, refresh, tables):
    key = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{SYSTEM}|{prompt}".encode()).hexdigest()
    cf = cache_dir / f"{acc}.json"
    if cf.exists() and not refresh:
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("key") == key and c.get("parsed"):
            return c["parsed"], "cached"
    parsed, status, reply = None, "error", ""
    for _ in range(2):
        reply = call_llm(prompt, model, max_tokens=4000, system=SYSTEM)
        try:
            parsed = parse_json(reply)
            compile_rules(parsed)
            compile_table_rules(parsed, tables)
            status = "ok"
            break
        except (ValueError, KeyError, TypeError, re.error, json.JSONDecodeError) as e:
            parsed, status = None, f"invalid: {e}"
    cf.write_text(json.dumps(dict(key=key, model=model, prompt=prompt, reply=reply, parsed=parsed),
                             ensure_ascii=False, indent=1), encoding="utf-8")
    return parsed, status


# ---------------------------------------------------------------- 主流程
def load_runs(meta):
    runs = defaultdict(list)
    with open(meta_file("run_metadata.tsv", meta), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            for s in r["sample_accession"].split(";"):
                runs[s].append(r["run_accession"])
    return runs


def gather(acc, pubs, cache, samples, attrs, sid):
    """读取已下载的论文和补充表，返回 (papers, tables, n_xml)。"""
    papers, tables, n_xml = [], [], 0
    ids = {s.get("alias", "") for s in samples[:200]} - {""}
    for p in pubs[:MAX_PAPERS]:
        xp, zp = fetch_pmc(p["pmcid"], cache)
        if xp:
            papers.append((p["title"], trim_paper(xml_text(xp), ids)))
            n_xml += 1
        elif p["pmid"]:
            papers.append((p["title"] + " (abstract only)", fetch_abstract(p["pmid"], cache)))
        if zp:
            tables += read_tables(zp)
    return papers, match_tables(tables, samples, sid), n_xml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=META,
                    help="old flat metadata dir; default = split layout in scripts/paths.py")
    ap.add_argument("--model", default=os.environ.get("EXTRACT_MODEL", "claude-sonnet-5"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fetch-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--studies", default="")
    ap.add_argument("--with-flagged", action="store_true", help="also include studies with label_samples coverage 0")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    m = a.meta

    info = {r["study_accession"]: r for r in read_tsv(meta_file("study_info.tsv", m))}
    done = select_studies(info.values())
    pubs = defaultdict(list)
    for p in read_tsv(meta_file("study_pubs.tsv", m)):
        if p["pmcid"]:
            pubs[p["study_accession"]].append(p)
    targets = {k for k, r in info.items() if r["population"] in ("case_control", "disease_only", "intervention")
               and k not in done and k in pubs}
    if a.with_flagged and (meta_file("label_summary.tsv", m)).exists():
        targets |= {r["study_accession"] for r in read_tsv(meta_file("label_summary.tsv", m))
                    if r["method"] == "llm" and r["coverage"] == "0.000" and r["study_accession"] in pubs}
    if a.studies:
        targets &= set(a.studies.split(","))
    targets = sorted(targets)[:a.limit] if a.limit else sorted(targets)
    log(f"target studies: {len(targets)}")

    samples = load_samples(m, set(targets))
    accs = {s["sample_accession"] for k in targets for s in samples[k]}
    attrs = load_attrs(m, accs)
    runs = load_runs(m)
    for k in targets:
        for s in samples[k]:
            s["runs"] = " ".join(runs.get(s["sample_accession"], []))
    sid = {s["sample_accession"]: sample_ids(s, attrs, runs) for k in targets for s in samples[k]}
    studies = {r["study_accession"]: r for r in read_tsv(meta_file("studies.tsv", m))}
    cache = meta_file("pmc_cache", m)

    gathered = {}
    with ThreadPoolExecutor(a.fetch_workers) as ex:
        futs = {ex.submit(gather, k, pubs[k], cache, samples[k], attrs, sid): k for k in targets}
        for i, f in enumerate(as_completed(futs), 1):
            k = futs[f]
            try:
                gathered[k] = f.result()
            except Exception as e:  # noqa: BLE001
                log(f"[warn] gather {k}: {e!r}")
                gathered[k] = ([], [], 0)
            if i % 25 == 0 or i == len(futs):
                log(f"fetch {i}/{len(futs)}")
    log(f"full text: {sum(g[2] > 0 for g in gathered.values())} studies; "
        f"matched supp tables: {sum(bool(g[1]) for g in gathered.values())} studies")
    if a.fetch_only:
        return
    if "ANTHROPIC_API_KEY" not in os.environ:
        sys.exit("Env var ANTHROPIC_API_KEY is required")

    cache_dir = meta_file("llm_paper_cache", m)
    cache_dir.mkdir(exist_ok=True)
    groups, summary, stat = [], [], Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {}
        for k in targets:
            papers, tables, _ = gathered[k]
            prompt = build_prompt(info[k], studies.get(k, {}), samples[k], attrs, papers, tables)
            futs[ex.submit(process, k, info[k], prompt, samples[k], attrs, tables, sid,
                           a.model, cache_dir, a.refresh)] = k
        for i, f in enumerate(as_completed(futs), 1):
            k = futs[f]
            papers, tables, n_xml = gathered[k]
            try:
                parsed, status, rows = f.result()
            except Exception as e:  # noqa: BLE001
                parsed, status, rows = None, f"error: {e}", None
            if rows is None:
                rows = [dict(status="unknown", condition="", group="", label_src="paper_default",
                             label_rule="failed") for _ in samples[k]]
            note = f"[xml={n_xml} tables={len(tables)}] " + str((parsed or {}).get("evidence") or "")
            summary.append(summarize(k, "paper", info[k], rows, status, note[:400]))
            groups += [dict(r, sample_accession=s["sample_accession"], study_accession=k)
                       for r, s in zip(rows, samples[k])]
            stat[status.split(":")[0]] += 1
            if i % 25 == 0 or i == len(futs):
                log(f"llm {i}/{len(futs)} {dict(stat)}")

    # 只写本次跑到的 study 会覆盖之前的结果，所以把旧文件里其他 study 的行保留下来
    gp, sp = meta_file("sample_groups_paper.tsv", m), meta_file("paper_label_summary.tsv", m)
    ran = set(targets)
    if gp.exists():
        groups = [r for r in read_tsv(gp) if r["study_accession"] not in ran] + groups
    if sp.exists():
        summary = [r for r in read_tsv(sp) if r["study_accession"] not in ran] + summary
    summary.sort(key=lambda r: r["study_accession"])
    write_tsv(gp, groups, GROUP_FIELDS)
    write_tsv(sp, summary, SUM_FIELDS)
    log("samples by status:", dict(Counter(g["status"] for g in groups)))
    log("samples by label_src:", dict(Counter(g["label_src"] for g in groups)))
    log("study flags:", dict(Counter(f for r in summary for f in r["flags"].split(",") if f)))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Study-level design extraction (step 2: LLM reads title/abstract).

For each study, the ENA title, abstract, project description, candidate paper titles, and a profile of
that study's sample values in samples_std.tsv (top site, country, age, raw disease values) are joined
into one input; the LLM returns fixed JSON. Results are cached per study; reruns only fill missing
ones, and a changed input (e.g. after re-standardizing) is re-extracted automatically.

Output (data/preprocess/metadata/):
  study_info.tsv     one row per study, columns in OUT_FIELDS; list fields joined with "; "
  llm_cache/         one JSON per study (input hash, model, raw reply)

Usage:
  python scripts/preprocess/metadata/m04_extract_study_info.py --limit 5           # small test first
  python scripts/preprocess/metadata/m04_extract_study_info.py --studies PRJDB10059,PRJNA123
  python scripts/preprocess/metadata/m04_extract_study_info.py --workers 4         # all
Env: ANTHROPIC_API_KEY, optional ANTHROPIC_BASE_URL; model from --model or EXTRACT_MODEL.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
csv.field_size_limit(sys.maxsize)
PROMPT_VERSION = "v1"

SCHEMA = {
    "is_human_oral": "true / false / \"partial\"（部分样本是人口腔，其余为其他部位或非人）",
    "population": "healthy_only / case_control / disease_only / intervention / cohort / method_or_mock / other",
    "diseases": "研究涉及的疾病或状态，英文标准名列表，如 [\"periodontitis\", \"dental caries\"]；没有则 []",
    "exposures": "干预或暴露因素列表，如 [\"smoking\", \"probiotic\", \"chlorhexidine\"]；没有则 []",
    "sample_types": "口腔采样类型列表，取值限于 saliva, tongue, dental_plaque, subgingival_plaque, "
                    "supragingival_plaque, buccal_mucosa, gingiva, palate, tonsil_pharynx, oral_mucosa, "
                    "oral_rinse, root_canal, peri_implant, oral_tissue, other",
    "non_oral_sites": "同一 study 里的非口腔部位列表，如 [\"feces\", \"skin\"]；没有则 []",
    "age_groups": "列表，取值限于 infant, child, adolescent, adult, elderly",
    "countries": "国家列表（英文）",
    "longitudinal": "true / false / null（是否同一人多时间点采样）",
    "sequencing": "16S / ITS / shotgun / metatranscriptome / mixed / other",
    "region_16s": "如 \"V4\"、\"V3-V4\"；不适用或未知为 null",
    "n_subjects": "受试者人数（整数），未提及为 null",
    "case_label_hint": "如何区分每个样本的病例/对照：指出可用的样本属性名或样本标题规律；无法判断为 null",
    "confidence": "high / medium / low",
    "notes": "一句话补充（中文），如“含阴性对照”“古 DNA 牙结石”",
}
OUT_FIELDS = ["study_accession", "n_samples", "study_title"] + list(SCHEMA) + ["model", "status"]

SYSTEM = ("You extract structured study-design metadata for a human oral microbiome database. "
          "Use only the information given; do not guess beyond it. Use null or [] when unknown. "
          "Reply with a single JSON object and nothing else.")


# ---------------------------------------------------------------- 输入拼装
def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def top(counter, k=8):
    return "; ".join(f"{v} ({n})" for v, n in counter.most_common(k))


def sample_profiles(meta):
    """每个 study 的样本取值概况，给 LLM 当参考。"""
    prof = defaultdict(lambda: defaultdict(Counter))
    for r in read_tsv(meta_file("samples_std.tsv", meta)):
        p = prof[r["study_accession"]]
        for k in ("body_site", "body_site_raw", "country", "age_group", "host_sex"):
            if r[k]:
                p[k][r[k]] += 1
        for part in filter(None, r["disease_raw"].split(" | ")):
            p["disease_raw"][part[:120]] += 1
    for r in read_tsv(meta_file("samples.tsv", meta)):
        if r["title"]:
            prof[r["study_accession"]]["sample_title"][r["title"][:120]] += 1
    return prof


def build_input(st, pubs, prof):
    lines = [f"Study accession: {st['study_accession']}",
             f"Title: {st.get('study_title') or st.get('project_title') or ''}"]
    desc = st.get("study_description") or st.get("description") or ""
    pdesc = st.get("project_description") or ""
    lines.append(f"Description: {desc[:6000]}")
    if pdesc and pdesc != desc:
        lines.append(f"Project description: {pdesc[:3000]}")
    if st.get("keywords"):
        lines.append(f"Keywords: {st['keywords']}")
    lines.append(f"Library strategies (runs): {st.get('strategies', '')}; samples: {st.get('n_samples', '')}")
    for p in pubs[:3]:
        lines.append(f"Candidate publication: {p.get('title', '')} ({p.get('journal', '')} {p.get('pub_year', '')})")
    labels = [("body_site", "Standardized body site"), ("body_site_raw", "Raw body-site values"),
              ("country", "Country"), ("age_group", "Age group"), ("host_sex", "Sex"),
              ("disease_raw", "Disease/group attributes"), ("sample_title", "Sample titles")]
    for k, name in labels:
        if prof.get(k):
            lines.append(f"{name} (value (n samples)): {top(prof[k], 12 if k == 'disease_raw' else 8)}")
    return "\n".join(lines)


def user_prompt(inp):
    schema = "\n".join(f'  "{k}": {v}' for k, v in SCHEMA.items())
    return f"{inp}\n\nReturn JSON with exactly these keys:\n{{\n{schema}\n}}"


# ---------------------------------------------------------------- 调用 LLM
def call_llm(prompt, model, max_tokens=1500, retries=6, system=None):
    url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/") + "/v1/messages"
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    body = {"model": model, "max_tokens": max_tokens, "system": system or SYSTEM,
            "messages": [{"role": "user", "content": prompt}]}
    for i in range(retries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=300)
            if r.status_code == 200:
                return "".join(c.get("text", "") for c in r.json().get("content", []))
            if r.status_code not in (408, 429, 500, 502, 503, 504, 529):
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = repr(e)
        wait = min(120, 5 * 2 ** i)
        log(f"[retry {i + 1}] {err}; sleep {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"giving up after {retries} retries")


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    s = m.group(0)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # 常见小错：行尾用了分号、对象末尾多逗号
        s = re.sub(r'(["\]\}\d]|true|false|null)\s*;\s*\n', r"\1,\n", s)
        s = re.sub(r",\s*([\}\]])", r"\1", s)
        return json.loads(s)


def flat(v):
    if isinstance(v, list):
        return "; ".join(str(x) for x in v)
    if v is None:
        return ""
    return str(v).lower() if isinstance(v, bool) else str(v)


def process(st, pubs, prof, model, cache_dir, refresh):
    acc = st["study_accession"]
    prompt = user_prompt(build_input(st, pubs, prof))
    key = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{SYSTEM}|{prompt}".encode()).hexdigest()
    cf = cache_dir / f"{acc}.json"
    if cf.exists() and not refresh:
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("key") == key and c.get("parsed"):
            return acc, c["parsed"], "cached"
    for attempt in range(2):   # 解析失败重问一次
        reply = call_llm(prompt, model)
        try:
            parsed, status = parse_json(reply), "ok"
            break
        except (ValueError, json.JSONDecodeError) as e:
            parsed, status = None, f"parse_error: {e}"
    cf.write_text(json.dumps(dict(key=key, model=model, prompt=prompt, reply=reply, parsed=parsed),
                             ensure_ascii=False, indent=1), encoding="utf-8")
    return acc, parsed, status


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=META,
                    help="old flat metadata dir; default = split layout in scripts/paths.py")
    ap.add_argument("--model", default=os.environ.get("EXTRACT_MODEL", "claude-sonnet-5"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N studies (for testing)")
    ap.add_argument("--studies", default="", help="comma-separated study accessions")
    ap.add_argument("--refresh", action="store_true", help="ignore cache and extract again")
    a = ap.parse_args()
    if "ANTHROPIC_API_KEY" not in os.environ:
        sys.exit("Env var ANTHROPIC_API_KEY is required")

    studies = read_tsv(meta_file("studies.tsv", a.meta))
    if a.studies:
        want = set(a.studies.split(","))
        studies = [s for s in studies if s["study_accession"] in want]
    if a.limit:
        studies = studies[:a.limit]
    pubs = defaultdict(list)
    for p in read_tsv(meta_file("study_pubs.tsv", a.meta)):
        pubs[p["study_accession"]].append(p)
    prof = sample_profiles(a.meta)
    cache_dir = meta_file("llm_cache", a.meta)
    cache_dir.mkdir(exist_ok=True)

    results, status = {}, Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, s, pubs[s["study_accession"]], prof[s["study_accession"]],
                          a.model, cache_dir, a.refresh): s["study_accession"] for s in studies}
        for i, f in enumerate(as_completed(futs), 1):
            acc = futs[f]
            try:
                _, parsed, st = f.result()
            except Exception as e:  # noqa: BLE001 单个失败不影响整体
                parsed, st = None, f"error: {e}"
            results[acc] = (parsed, st)
            status[st.split(":")[0]] += 1
            if i % 50 == 0 or i == len(futs):
                log(f"{i}/{len(futs)} {dict(status)}")

    # 写全部有缓存的 study（不止本次处理的），便于分批跑
    rows = []
    for s in read_tsv(meta_file("studies.tsv", a.meta)):
        acc = s["study_accession"]
        if acc in results:
            parsed, st = results[acc]
        else:
            cf = cache_dir / f"{acc}.json"
            if not cf.exists():
                continue
            c = json.loads(cf.read_text(encoding="utf-8"))
            parsed, st = c.get("parsed"), "cached(stale?)"
        row = dict(study_accession=acc, n_samples=s.get("n_samples", ""),
                   study_title=s.get("study_title", ""), model=a.model, status=st)
        for k in SCHEMA:
            row[k] = flat((parsed or {}).get(k))
        rows.append(row)
    write_tsv(meta_file("study_info.tsv", a.meta), rows, OUT_FIELDS)
    if rows:
        for k in ("population", "sequencing", "is_human_oral", "confidence"):
            log(k, dict(Counter(r[k] for r in rows).most_common(8)))


if __name__ == "__main__":
    main()

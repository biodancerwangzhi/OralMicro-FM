#!/usr/bin/env python3
"""Fetch full sample / run / study metadata for the catalog (public ENA and Europe PMC APIs only).

Steps:
  samples  ENA Browser API, sample XML in batches: all SAMPLE_ATTRIBUTEs (including custom fields)
  runs     ENA Portal API, extended read_run fields per study (library method, primers, sex/age/disease index fields)
  studies  ENA Portal API, study title/abstract + literature links from project XML
  pubs     Europe PMC full-text search for papers citing the study accession (candidates, need checking)
  summary  attribute coverage summary tag_summary.tsv (input for standardization)
  all      run all steps above in order

Output (default data/preprocess/metadata/):
  sample_attributes.tsv  long table: sample_accession, tag, value, units (kept as is)
  samples.tsv            one row per sample: accession, alias, title, description, taxon, center, n attributes
  runs_ext.tsv           one row per run: extended fields
  studies.tsv            one row per study: title, abstract, literature links
  study_pubs.tsv         candidate papers from Europe PMC
  tag_summary.tsv        per attribute name: n samples, n studies, common values
  cache/                 raw response cache (gzip), reused on reruns

Usage:
  python scripts/preprocess/metadata/m02_fetch_metadata.py all
  python scripts/preprocess/metadata/m02_fetch_metadata.py samples --limit 500     # small test
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import ENA_SEARCH, http, log, write_tsv, parse_tsv  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file, CATALOG as CATALOG_DIR  # noqa: E402
CATALOG = CATALOG_DIR / "oral_catalog.tsv"
ENA_XML = "https://www.ebi.ac.uk/ena/browser/api/xml/"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
csv.field_size_limit(sys.maxsize)

RUN_EXT_FIELDS = [
    "run_accession", "experiment_accession", "sample_accession", "study_accession",
    "experiment_title", "library_name", "library_construction_protocol", "library_selection",
    "library_source", "library_strategy", "target_gene", "nominal_length",
    "sequencing_primer_provider", "sequencing_primer_catalog", "sequencing_method",
    "host_sex", "sex", "age", "disease", "host_status", "host_phenotype", "host_body_site",
    "tissue_type", "sample_description", "sample_collection", "collection_date", "country",
    "center_name", "run_date", "submitted_format", "submitted_bytes", "fastq_bytes",
]
STUDY_FIELDS = [
    "study_accession", "secondary_study_accession", "study_title", "study_name",
    "study_description", "description", "center_name", "first_public", "last_updated",
    "keywords", "parent_study_accession", "geo_accession",
]

# ---------------------------------------------------------------- 通用
def load_catalog(path, all_rows=False):
    """返回人类口腔 16S/WGS 的 catalog 行（all_rows=True 时不过滤）。"""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if all_rows or (r["is_human"] == "yes" and r["library_strategy"] in ("AMPLICON", "WGS")):
                rows.append(r)
    log(f"catalog: {len(rows)} runs")
    return rows


def cached(cache, name, fetch):
    """按名字缓存原始响应文本（gzip）；fetch() 返回 str。"""
    p = cache / name
    if p.exists():
        return gzip.decompress(p.read_bytes()).decode("utf-8")
    text = fetch()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(text.encode("utf-8")))
    tmp.replace(p)
    return text


def batch_key(accs):
    return hashlib.sha1(",".join(accs).encode()).hexdigest()[:16]


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def xml_batch(cache, kind, accs):
    def fetch():
        r = http("GET", ENA_XML + ",".join(accs))
        return r.text if r is not None else ""
    try:
        return cached(cache, f"{kind}/{batch_key(accs)}.xml.gz", fetch)
    except Exception as e:   # 单批失败不中断全局；不缓存，下次运行会重试
        log(f"[warn] {kind} batch failed ({len(accs)} items, first {accs[0]}): {str(e)[:150]}")
        return ""


def txt(el, path):
    x = el.find(path)
    return (x.text or "").strip() if x is not None and x.text else ""


def run_pool(fn, items, workers, label):
    out, n = [], len(items)
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(fn, items), 1):
            out.append(res)
            if i % 50 == 0 or i == n:
                log(f"{label}: {i}/{n}")
    return out

# ---------------------------------------------------------------- samples
def parse_samples(text):
    """解析 SAMPLE_SET XML -> [(sample_row, [(tag, value, units), ...])]。"""
    if not text.strip():
        return []
    out = []
    for s in ET.fromstring(text).iter("SAMPLE"):
        ids = s.find("IDENTIFIERS")
        sec = [x.text for x in ids.findall("SECONDARY_ID")] if ids is not None else []
        row = {"sample_accession": s.get("accession", ""), "alias": s.get("alias", ""),
               "center_name": s.get("center_name", ""), "broker_name": s.get("broker_name", ""),
               "secondary_ids": ";".join(x for x in sec if x),
               "title": txt(s, "TITLE"), "description": txt(s, "DESCRIPTION"),
               "taxon_id": txt(s, "SAMPLE_NAME/TAXON_ID"),
               "scientific_name": txt(s, "SAMPLE_NAME/SCIENTIFIC_NAME")}
        attrs = []
        for a in s.iter("SAMPLE_ATTRIBUTE"):
            tag = txt(a, "TAG")
            if tag:
                attrs.append((tag, txt(a, "VALUE"), txt(a, "UNITS")))
        row["n_attributes"] = len(attrs)
        out.append((row, attrs))
    return out


def url_chunks(accs, n, max_chars=6000):
    """每批最多 n 个编号，且拼接后的网址不超过 max_chars（避免 414）。"""
    out, cur, size = [], [], 0
    for x in accs:
        if cur and (len(cur) >= n or size + len(x) + 1 > max_chars):
            out.append(cur)
            cur, size = [], 0
        cur.append(x)
        size += len(x) + 1
    return out + ([cur] if cur else [])


def step_samples(a, cache, out, cat):
    study_of = {}
    for r in cat:
        # 少数 run 由多个样本合并，sample_accession 用 ; 分隔
        for s in r["sample_accession"].split(";"):
            if s.strip():
                study_of.setdefault(s.strip(), r["study_accession"])
    accs = sorted(study_of)
    if a.limit:
        accs = accs[:a.limit]
    batches = url_chunks(accs, a.batch)
    log(f"samples: {len(accs)} samples, {len(batches)} batches ({a.batch} each)")
    texts = run_pool(lambda b: xml_batch(cache, "sample_xml", b), batches, a.workers, "sample xml")
    samples, attrs, seen = [], [], set()
    for t in texts:
        for row, at in parse_samples(t):
            acc = row["sample_accession"]
            if acc in seen:
                continue
            seen.add(acc)
            row["study_accession"] = study_of.get(acc, "")
            samples.append(row)
            attrs += [{"sample_accession": acc, "tag": k, "value": v, "units": u} for k, v, u in at]
    missing = [x for x in accs if x not in seen]
    log(f"samples: fetched {len(samples)}, missing {len(missing)}")
    write_tsv(meta_file("samples.tsv", out), samples,
              ["sample_accession", "study_accession", "alias", "secondary_ids", "title",
               "description", "taxon_id", "scientific_name", "center_name", "broker_name",
               "n_attributes"])
    write_tsv(meta_file("sample_attributes.tsv", out), attrs, ["sample_accession", "tag", "value", "units"])
    (meta_file("samples_missing.txt", out)).write_text("\n".join(missing) + ("\n" if missing else ""))

# ---------------------------------------------------------------- runs
def step_runs(a, cache, out, cat):
    want = {r["run_accession"] for r in cat}
    studies = sorted({r["study_accession"] for r in cat if r["study_accession"]})
    if a.limit:
        studies = studies[:max(1, a.limit // 100)]

    def fetch(st):
        def f():
            r = http("POST", ENA_SEARCH, data={"result": "read_run", "query": f'study_accession="{st}"',
                                              "fields": ",".join(RUN_EXT_FIELDS), "format": "tsv",
                                              "limit": 0})
            return r.text if r is not None else ""
        return parse_tsv(cached(cache, f"run_tsv/{st}.tsv.gz", f))

    rows = [r for rs in run_pool(fetch, studies, a.workers, "runs") for r in rs
            if r.get("run_accession") in want]
    write_tsv(meta_file("runs_ext.tsv", out), rows, RUN_EXT_FIELDS)


# ---------------------------------------------------------------- studies
def parse_projects(text):
    out = {}
    if not text.strip():
        return out
    for p in ET.fromstring(text).iter("PROJECT"):
        links = defaultdict(list)
        for x in p.iter("XREF_LINK"):
            db, i = txt(x, "DB"), txt(x, "ID")
            if db and i and not db.startswith("ENA-"):
                links[db.upper()].append(i)
        attrs = {txt(x, "TAG"): txt(x, "VALUE") for x in p.iter("PROJECT_ATTRIBUTE")}
        out[p.get("accession", "")] = {
            "project_title": txt(p, "TITLE"), "project_description": txt(p, "DESCRIPTION"),
            "xref_pubmed": ";".join(links.pop("PUBMED", [])),
            "xref_doi": ";".join(links.pop("DOI", [])),
            "xref_other": ";".join(f"{k}:{v}" for k, vs in links.items() for v in vs),
            "project_attributes": json.dumps(attrs, ensure_ascii=False) if attrs else ""}
    return out


def step_studies(a, cache, out, cat):
    n_runs, n_samples, types = Counter(), defaultdict(set), defaultdict(Counter)
    for r in cat:
        st = r["study_accession"]
        n_runs[st] += 1
        n_samples[st].add(r["sample_accession"])
        types[st][r["library_strategy"]] += 1
    studies = sorted(s for s in n_runs if s)
    if a.limit:
        studies = studies[:max(1, a.limit // 100)]

    def fetch_meta(b):
        def f():
            q = " OR ".join(f'study_accession="{s}"' for s in b)
            r = http("POST", ENA_SEARCH, data={"result": "study", "query": q, "format": "tsv",
                                              "fields": ",".join(STUDY_FIELDS), "limit": 0})
            return r.text if r is not None else ""
        return parse_tsv(cached(cache, f"study_tsv/{batch_key(b)}.tsv.gz", f))

    meta = {r["study_accession"]: r for rs in run_pool(fetch_meta, chunks(studies, 50), a.workers,
                                                       "study meta") for r in rs}
    proj = {}
    for t in run_pool(lambda b: xml_batch(cache, "project_xml", b), chunks(studies, 100),
                      a.workers, "project xml"):
        proj.update(parse_projects(t))
    rows = []
    for s in studies:
        row = {"study_accession": s, "n_runs": n_runs[s], "n_samples": len(n_samples[s]),
               "strategies": ";".join(f"{k}:{v}" for k, v in types[s].most_common())}
        row.update(meta.get(s, {}))
        row.update(proj.get(s, {}))
        rows.append(row)
    write_tsv(meta_file("studies.tsv", out), rows,
              STUDY_FIELDS[:1] + ["n_runs", "n_samples", "strategies"] + STUDY_FIELDS[1:] +
              ["project_title", "project_description", "xref_pubmed", "xref_doi", "xref_other",
               "project_attributes"])

# ---------------------------------------------------------------- pubs
def step_pubs(a, cache, out, cat):
    """Europe PMC 全文检索提到 study 编号（PRJ / SRP|ERP|DRP）的文献。结果是候选，可能有误报。"""
    sec = {}
    for r in cat:
        if r["study_accession"]:
            sec.setdefault(r["study_accession"], r["secondary_study_accession"])
    studies = sorted(sec)
    if a.limit:
        studies = studies[:max(1, a.limit // 100)]

    def fetch(st):
        q = " OR ".join(f'"{x}"' for x in (st, sec[st]) if x)

        def f():
            r = http("GET", EPMC, params={"query": q, "format": "json", "resultType": "lite",
                                          "pageSize": 100})
            return r.text if r is not None else "{}"
        d = json.loads(cached(cache, f"epmc/{st}.json.gz", f) or "{}")
        hits = d.get("resultList", {}).get("result", [])
        return [{"study_accession": st, "query": q, "hit_count": d.get("hitCount", 0),
                 "source": h.get("source", ""), "pmid": h.get("pmid", ""),
                 "pmcid": h.get("pmcid", ""), "doi": h.get("doi", ""),
                 "pub_year": h.get("pubYear", ""), "journal": h.get("journalTitle", ""),
                 "title": h.get("title", "")} for h in hits]

    rows = [r for rs in run_pool(fetch, studies, a.workers, "europepmc") for r in rs]
    write_tsv(meta_file("study_pubs.tsv", out), rows,
              ["study_accession", "query", "hit_count", "source", "pmid", "pmcid", "doi",
               "pub_year", "journal", "title"])
    log(f"pubs: {len({r['study_accession'] for r in rows})}/{len(studies)} studies have candidate papers")


# ---------------------------------------------------------------- summary
def step_summary(a, cache, out, cat):
    """每个属性名的覆盖情况和常见取值，作为下一步标准化的输入。"""
    study_of = {}
    with open(meta_file("samples.tsv", out), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            study_of[r["sample_accession"]] = r["study_accession"]
    n_samp, n_study, vals = Counter(), defaultdict(set), defaultdict(Counter)
    seen = set()   # 同一样本同一属性名可能重复出现，只计一次
    with open(meta_file("sample_attributes.tsv", out), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            t = r["tag"].strip().lower()
            if (r["sample_accession"], t) in seen:
                continue
            seen.add((r["sample_accession"], t))
            n_samp[t] += 1
            n_study[t].add(study_of.get(r["sample_accession"], ""))
            if len(vals[t]) < 5000:
                vals[t][r["value"][:80]] += 1
    total = len(study_of)
    rows = [{"tag": t, "n_samples": n, "frac_samples": round(n / total, 4) if total else 0,
             "n_studies": len(n_study[t]),
             "n_distinct_values": len(vals[t]),
             "top_values": " | ".join(f"{v} ({c})" for v, c in vals[t].most_common(8))}
            for t, n in n_samp.most_common()]
    write_tsv(meta_file("tag_summary.tsv", out), rows,
              ["tag", "n_samples", "frac_samples", "n_studies", "n_distinct_values", "top_values"])
    log(f"summary: {total} samples, {len(rows)} attribute names")
    for r in rows[:40]:
        print(f"  {r['tag'][:40]:40s} {r['frac_samples']:6.1%} {r['n_studies']:5d} studies")


# ---------------------------------------------------------------- main
STEPS = {"samples": step_samples, "runs": step_runs, "studies": step_studies,
         "pubs": step_pubs, "summary": step_summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS) + ["all"])
    ap.add_argument("--catalog", default=str(CATALOG))
    ap.add_argument("--out", default=None, help="old flat metadata dir; default = split layout")
    ap.add_argument("--all-runs", action="store_true", help="do not filter to human 16S/WGS; take the whole catalog")
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests (ENA rate-limits high concurrency)")
    ap.add_argument("--batch", type=int, default=100, help="samples per XML request")
    ap.add_argument("--limit", type=int, default=0, help="only the first N samples (for testing)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else None
    cache = meta_file("cache", out)
    cache.mkdir(parents=True, exist_ok=True)
    cat = load_catalog(a.catalog, a.all_runs)
    for s in (list(STEPS) if a.step == "all" else [a.step]):
        log(f"== {s} ==")
        STEPS[s](a, cache, out, cat)


if __name__ == "__main__":
    main()

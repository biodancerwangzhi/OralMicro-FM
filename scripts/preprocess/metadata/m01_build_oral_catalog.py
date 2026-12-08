#!/usr/bin/env python3
"""Build the oral sample catalog (ENA) and align it with Qiita / MGnify.

Steps:
  ena     ENA Portal API: search read_run by oral taxon + sampling-site keywords, build the catalog
  qiita   redbiom (Qiita public Webdis): search oral samples, flag 16S Deblur tables, align by accession
  mgnify  MGnify API: search analyses under oral biomes, align by run / sample accession
  merge   merge into oral_catalog.tsv and print a summary
  all     run all steps above in order

Output (default data/external/catalog/):
  ena_runs.tsv              ENA catalog (one run per row)
  qiita_oral_samples.tsv    Qiita oral samples (one Qiita sample per row) with Deblur / ENA alignment
  mgnify_oral_analyses.tsv  MGnify oral analyses (one analysis per row) with ENA alignment
  *_backfill.tsv            runs found in Qiita / MGnify but missing from the catalog (backfilled from ENA)
  oral_catalog.tsv          merged catalog
  cache/                    intermediate cache reused on reruns (--refresh ignores it)

Usage:
  python scripts/preprocess/metadata/m01_build_oral_catalog.py all
  python scripts/preprocess/metadata/m01_build_oral_catalog.py qiita --workers 8
"""
import argparse
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

ENA_SEARCH = "https://www.ebi.ac.uk/ena/portal/api/search"
REDBIOM_HOST = "http://qiita.ucsd.edu:7329"
MGNIFY_API = "https://www.ebi.ac.uk/metagenomics/api/v1"
MGNIFY_ORAL_BIOME = "root:Host-associated:Human:Digestive system:Oral"

# 口腔相关 taxon：human oral metagenome / human saliva metagenome / oral metagenome
ORAL_TAXIDS = ["447426", "1679718", "1227552"]
# 对其他宏基因组 taxon（tax_tree(408169)）按采样部位关键词补充检索
ENA_KEYWORD_FIELDS = ["host_body_site", "isolation_source", "environment_material"]
ENA_KEYWORDS = ["oral", "saliva", "mouth", "tongue", "plaque", "gingiv", "buccal",
                "dental", "periodont", "tonsil", "throat", "palat", "tooth"]
# 采样部位文本判定：命中 ORAL_RE 且不命中 NON_ORAL_RE 视为口腔
ORAL_RE = re.compile(
    r"(?<![a-z])(oral|saliva|salivary|mouth|tongue|plaque|gingiva\w*|subgingival|"
    r"supragingival|buccal|dental|periodont\w*|tonsil\w*|throat|palat\w*|tooth|teeth|"
    r"oropharyn\w*|oral[ _]cavity|mouthwash)", re.I)
NON_ORAL_RE = re.compile(
    r"coral|arter|carotid|atheroscl|gavage|oral (antibiotic|administration|drug|dose)", re.I)
HUMAN_RE = re.compile(r"homo sapiens|(?<![a-z])human", re.I)

ENA_FIELDS = [
    "run_accession", "sample_accession", "secondary_sample_accession", "experiment_accession",
    "study_accession", "secondary_study_accession", "sample_alias", "experiment_alias",
    "run_alias", "tax_id", "scientific_name", "host_tax_id", "host_scientific_name",
    "host_body_site", "isolation_source", "environment_material", "disease", "host_status",
    "library_strategy", "library_source", "library_selection", "library_layout",
    "target_gene", "instrument_platform", "instrument_model", "read_count", "base_count",
    "country", "collection_date", "sample_title", "study_title", "first_public",
    "fastq_ftp", "fastq_md5",
]
EXTRA_FIELDS = ["catalog_source", "oral_evidence", "is_human", "qiita_sample_id_from_alias"]
RUN_FIELDS = ENA_FIELDS + EXTRA_FIELDS

QIITA_ALIAS_RE = re.compile(r"^qiita_sid_\d+:(.+)$")
RUN_ACC_RE = re.compile(r"^[SED]RR\d+$")
SAMPLE_ACC_RE = re.compile(r"^(SAM[END][A-Z]?\d+|[SED]RS\d+)$")
EMBEDDED_SAMPLE_RE = re.compile(r"(?<![A-Z])([SED]RS\d{6,})")
EMBEDDED_RUN_RE = re.compile(r"(?<![A-Z])([SED]RR\d{6,})")

_local = threading.local()


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, file=sys.stderr, flush=True)


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "OralMicro-FM-catalog/0.1"
    return _local.s


def http(method, url, retries=5, timeout=300, **kw):
    """带重试的请求；204 返回 None。"""
    for i in range(retries):
        try:
            r = session().request(method, url, timeout=timeout, **kw)
            if r.status_code == 204:
                return None
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            err = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            err = repr(e)
        log(f"retry {i + 1}/{retries} {url[:100]}: {err}")
        time.sleep(2 ** i)
    raise RuntimeError(f"failed after {retries} retries: {url}")


# ---------------------------------------------------------------- TSV 工具
def _clean(v):
    return "" if v is None else str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for r in rows:
            f.write("\t".join(_clean(r.get(k)) for k in fields) + "\n")
    log(f"wrote {len(rows)} rows -> {path}")


def parse_tsv(text):
    lines = [l.rstrip("\r") for l in text.split("\n") if l.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    return [dict(zip(header, l.split("\t"))) for l in lines[1:]]


def read_tsv(path):
    return parse_tsv(Path(path).read_text(encoding="utf-8"))


def split_multi(v):
    return [x.strip() for x in re.split(r"[;,]", v or "") if x.strip()]


# ---------------------------------------------------------------- ENA
def ena_search(query=None, include_accessions=None, limit=0):
    data = {"result": "read_run", "fields": ",".join(ENA_FIELDS),
            "format": "tsv", "limit": str(limit)}
    if query:
        data["query"] = query
    if include_accessions:
        data["includeAccessions"] = ",".join(include_accessions)
    r = http("POST", ENA_SEARCH, data=data, timeout=1800)
    return parse_tsv(r.text) if r is not None else []


def ena_fetch_by_accessions(accessions, chunk=100):
    """按 run 或 sample accession 从 ENA 拉 run 记录。"""
    runs = sorted({a for a in accessions if RUN_ACC_RE.match(a)})
    samples = sorted({a for a in accessions if SAMPLE_ACC_RE.match(a)})
    out = []
    for i in range(0, len(runs), chunk):
        out += ena_search(include_accessions=runs[i:i + chunk])
    for i in range(0, len(samples), chunk):
        part = samples[i:i + chunk]
        q = " OR ".join(
            f'{"sample_accession" if a.startswith("SAM") else "secondary_sample_accession"}="{a}"'
            for a in part)
        out += ena_search(query=q)
    return out


def site_text(row, fields):
    return " | ".join(row.get(f, "") for f in fields if row.get(f))


def oral_evidence(text):
    """返回命中的口腔关键词；无命中或被排除返回空串。"""
    if not text or NON_ORAL_RE.search(text):
        return ""
    m = ORAL_RE.search(text)
    return m.group(0).lower() if m else ""


def annotate(row, source):
    row["catalog_source"] = source
    if row.get("tax_id") in ORAL_TAXIDS:
        row["oral_evidence"] = f"taxon:{row.get('scientific_name', '')}"
    else:
        row["oral_evidence"] = oral_evidence(
            site_text(row, ["host_body_site", "isolation_source", "environment_material"]))
    row["is_human"] = "yes" if (
        row.get("host_tax_id") == "9606"
        or HUMAN_RE.search(row.get("host_scientific_name", ""))
        or HUMAN_RE.search(row.get("scientific_name", ""))) else "no"
    m = QIITA_ALIAS_RE.match(row.get("sample_alias", ""))
    row["qiita_sample_id_from_alias"] = m.group(1) if m else ""
    return row


def ena_keyword_query():
    kw = " OR ".join(f'{f}="*{k}*"' for f in ENA_KEYWORD_FIELDS for k in ENA_KEYWORDS)
    not_tax = " AND ".join(f"NOT tax_eq({t})" for t in ORAL_TAXIDS)
    return f"tax_tree(408169) AND {not_tax} AND ({kw})"


def step_ena(out):
    runs = {}
    for t in ORAL_TAXIDS:
        log(f"ENA: tax_eq({t}) ...")
        rows = ena_search(query=f"tax_eq({t})")
        log(f"  {len(rows)} runs")
        for r in rows:
            runs.setdefault(r["run_accession"], annotate(r, "ena_taxon"))
    log("ENA: keyword search on other metagenome taxa ...")
    rows = ena_search(query=ena_keyword_query())
    kept = 0
    for r in rows:
        annotate(r, "ena_keyword")
        # ENA 通配符会误中 coral 等，用正则复核
        if r["oral_evidence"] and r["run_accession"] not in runs:
            runs[r["run_accession"]] = r
            kept += 1
    log(f"  {len(rows)} hits, {kept} kept after site regex check")
    write_tsv(out / "ena_runs.tsv", list(runs.values()), RUN_FIELDS)


def index_runs(rows):
    """建 run / sample / qiita alias -> runs 的索引。"""
    idx = {"run": {}, "sample": defaultdict(list), "alias": defaultdict(list)}
    for r in rows:
        idx["run"][r["run_accession"]] = r
        for k in [r.get("sample_accession", "")] + split_multi(r.get("secondary_sample_accession")):
            if k:
                idx["sample"][k].append(r)
        if r.get("qiita_sample_id_from_alias"):
            idx["alias"][r["qiita_sample_id_from_alias"]].append(r)
    return idx


# ---------------------------------------------------------------- Qiita / redbiom
def redbiom(cmd, *args, timeout=600):
    """通过 Webdis 执行 redis 命令（与 redbiom 客户端相同的接口）。"""
    path = "/".join([cmd] + [quote(str(a), safe=":") for a in args]) + ".json"
    r = http("POST", REDBIOM_HOST, data=path, timeout=timeout)
    return r.json()[cmd]


# redbiom 文本索引是 Porter 词干（小写），用于粗筛候选样本
QIITA_STEMS = ["saliva", "oral", "mouth", "tongu", "plaqu", "gingiv", "subgingiv",
               "supragingiv", "buccal", "dental", "periodont", "tonsil", "throat",
               "palat", "tooth", "teeth"]
QIITA_SITE_FIELDS = ["body_site", "host_body_site", "body_habitat", "body_product",
                     "host_body_product", "env_material", "sample_type",
                     "scientific_name", "qiita_empo_3", "empo_3"]
QIITA_FIELDS = QIITA_SITE_FIELDS + [
    "qiita_study_id", "host_taxid", "host_scientific_name", "run_accession",
    "sample_accession", "secondary_sample_accession", "biosample_accession"]


def qiita_metadata(cache, refresh, workers, extra_ids):
    """文本检索候选样本，再批量取关键元数据字段。"""
    f = cache / "qiita_metadata.json"
    if f.exists() and not refresh:
        meta = json.loads(f.read_text())
    else:
        ids = set()
        for s in QIITA_STEMS:
            hit = redbiom("SMEMBERS", f"metadata:text-search:{s}")
            log(f"Qiita text-search '{s}': {len(hit)}")
            ids.update(hit)
        ids = sorted(ids)
        log(f"Qiita candidates: {len(ids)}")
        cats = set(redbiom("SMEMBERS", "metadata:categories-represented"))
        meta = {i: {} for i in ids}
        for cat in [c for c in QIITA_FIELDS if c in cats]:
            batches = [ids[i:i + 500] for i in range(0, len(ids), 500)]

            def get(b, cat=cat):
                return b, redbiom("HMGET", f"metadata:category:{cat}", *b)
            try:
                with ThreadPoolExecutor(workers) as ex:
                    for b, vals in ex.map(get, batches):
                        for i, v in zip(b, vals):
                            if v is not None:
                                meta[i][cat] = v
            except RuntimeError as e:
                log(f"skip category {cat}: {e}")
            log(f"  fetched category {cat}")
        f.write_text(json.dumps(meta))
    for i in extra_ids:
        meta.setdefault(i, {})
    return meta


DEBLUR_RE = re.compile(r"^Deblur.*-16S-(.+?)-(\d+)nt-", re.I)


def deblur_membership(cache, refresh, targets):
    """遍历所有 16S Deblur context，记录目标样本出现在哪些 context / artifact。"""
    f = cache / "qiita_deblur.json"
    if f.exists() and not refresh:
        hits = json.loads(f.read_text())
    else:
        contexts = sorted(c for c in redbiom("HKEYS", "state:contexts") if DEBLUR_RE.match(c))
        log(f"Qiita 16S Deblur contexts: {len(contexts)}")
        hits = defaultdict(list)
        for c in contexts:
            members = redbiom("SMEMBERS", f"{c}:samples-represented", timeout=1800)
            n = 0
            for m in members:
                tag, _, sid = m.partition("_")
                if sid in targets:
                    hits[sid].append([c, tag])
                    n += 1
            log(f"  {c}: {len(members)} samples, {n} target")
        f.write_text(json.dumps(hits))
    return hits


def qiita_match(sid, md, idx):
    """Qiita 样本 -> ENA runs：优先 sample_alias，其次元数据里的 run / sample accession。"""
    if idx["alias"].get(sid):
        return idx["alias"][sid], "sample_alias"
    runs = [idx["run"][a] for a in split_multi(md.get("run_accession")) if a in idx["run"]]
    if runs:
        return runs, "run_accession"
    for k in ("sample_accession", "secondary_sample_accession", "biosample_accession"):
        for a in split_multi(md.get(k)):
            if idx["sample"].get(a):
                return idx["sample"][a], k
    # HMP 等从 SRA 导入的研究，样本名里带 SRS / SRR（如 1928.SRS047658.SRX022036.SRR057609）
    for a in EMBEDDED_SAMPLE_RE.findall(sid):
        if idx["sample"].get(a):
            return idx["sample"][a], "sample_id_embedded_srs"
    runs = [idx["run"][a] for a in EMBEDDED_RUN_RE.findall(sid) if a in idx["run"]]
    if runs:
        return runs, "sample_id_embedded_srr"
    return [], ""


QIITA_OUT_FIELDS = [
    "qiita_sample_id", "qiita_study_id", "oral_evidence", "is_human", "has_deblur_16s",
    "deblur_regions", "deblur_contexts", "qiita_artifact_tags", "ena_match", "in_ena_catalog",
    "ena_run_accessions", "ena_sample_accession", "ena_library_strategies",
] + QIITA_FIELDS


def step_qiita(out, workers, refresh):
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    ena = read_tsv(out / "ena_runs.tsv")
    idx = index_runs(ena)
    alias_ids = set(idx["alias"])
    meta = qiita_metadata(cache, refresh, workers, alias_ids)

    # 口腔判定：Qiita 部位字段命中，或 ENA 总清单里以 qiita alias 出现（已是口腔 run）
    oral = {}
    for sid, md in meta.items():
        ev = oral_evidence(site_text(md, QIITA_SITE_FIELDS))
        if ev:
            oral[sid] = ev
        elif sid in alias_ids:
            oral[sid] = "ena_catalog"
    log(f"Qiita oral samples: {len(oral)}")

    # 回填：Qiita 口腔样本在总清单里找不到的，按研究 alias 和 accession 去 ENA 查
    unmatched = [s for s in oral if not qiita_match(s, meta[s], idx)[0]]
    backfill = []
    if unmatched:
        studies = sorted({s.split(".", 1)[0] for s in unmatched})
        log(f"backfill: {len(unmatched)} unmatched samples in {len(studies)} studies")
        want = set(unmatched)
        accs = {a for s in unmatched for k in ("run_accession", "sample_accession",
                "secondary_sample_accession", "biosample_accession")
                for a in split_multi(meta[s].get(k))}
        accs |= {a for s in unmatched
                 for a in EMBEDDED_SAMPLE_RE.findall(s) + EMBEDDED_RUN_RE.findall(s)}
        for st in studies:
            for r in ena_search(query=f'sample_alias="qiita_sid_{st}:*"'):
                annotate(r, "qiita_backfill")
                if r["qiita_sample_id_from_alias"] in want:
                    backfill.append(r)
        backfill += [annotate(r, "qiita_backfill") for r in ena_fetch_by_accessions(accs)]
        known = set(idx["run"])
        backfill = list({r["run_accession"]: r for r in backfill
                         if r["run_accession"] not in known}.values())
    write_tsv(out / "qiita_backfill.tsv", backfill, RUN_FIELDS)
    idx = index_runs(ena + backfill)

    deblur = deblur_membership(cache, refresh, set(oral))
    rows = []
    for sid, ev in sorted(oral.items()):
        md = meta[sid]
        runs, how = qiita_match(sid, md, idx)
        hits = deblur.get(sid, [])
        regions = sorted({"%s:%snt" % DEBLUR_RE.match(c).groups() for c, _ in hits})
        human = (md.get("host_taxid") == "9606"
                 or HUMAN_RE.search(site_text(md, ["host_scientific_name", "scientific_name"]))
                 or any(r["is_human"] == "yes" for r in runs))
        rows.append(dict(
            md, qiita_sample_id=sid, qiita_study_id=md.get("qiita_study_id") or sid.split(".", 1)[0],
            oral_evidence=ev, is_human="yes" if human else "no",
            has_deblur_16s="yes" if hits else "no", deblur_regions=";".join(regions),
            deblur_contexts=";".join(sorted({c for c, _ in hits})),
            qiita_artifact_tags=";".join(sorted({t for _, t in hits})),
            ena_match=how or "none",
            in_ena_catalog="yes" if any(r["catalog_source"].startswith("ena") for r in runs) else "no",
            ena_run_accessions=";".join(r["run_accession"] for r in runs),
            ena_sample_accession=";".join(sorted({r["sample_accession"] for r in runs})),
            ena_library_strategies=";".join(sorted({r["library_strategy"] for r in runs}))))
    write_tsv(out / "qiita_oral_samples.tsv", rows, QIITA_OUT_FIELDS)


# ---------------------------------------------------------------- MGnify
def mgnify_all(url, params, workers):
    """JSON:API 分页并发拉取。"""
    params = dict(params, page_size=100)
    first = http("GET", url, params=dict(params, page=1)).json()
    pages = first["meta"]["pagination"]["pages"]
    log(f"MGnify {url.rsplit('/', 1)[-1]}: {first['meta']['pagination']['count']} items, {pages} pages")

    def get(p):
        return http("GET", url, params=dict(params, page=p)).json()["data"]
    data = list(first["data"])
    with ThreadPoolExecutor(workers) as ex:
        for i, d in enumerate(ex.map(get, range(2, pages + 1)), 2):
            data += d
            if i % 50 == 0:
                log(f"  page {i}/{pages}")
    return data


def rel_id(item, name):
    d = (item.get("relationships", {}).get(name) or {}).get("data")
    return d.get("id", "") if isinstance(d, dict) else ""


MGNIFY_FIELDS = [
    "analysis_accession", "experiment_type", "pipeline_version", "instrument_model",
    "run_accession", "sample_accession", "biosample", "assembly_accession", "study_accession",
    "biome", "environment_material", "host_tax_id", "ena_match", "in_ena_catalog",
    "ena_run_accessions",
]


def mgnify_rows(cache, refresh, workers):
    f = cache / "mgnify_analyses.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    biome_url = f"{MGNIFY_API}/biomes/{quote(MGNIFY_ORAL_BIOME, safe=':')}/samples"
    samples = {}
    for s in mgnify_all(biome_url, {}, workers):
        a = s["attributes"]
        samples[s["id"]] = dict(biosample=a.get("biosample") or "", biome=rel_id(s, "biome"),
                                environment_material=a.get("environment-material") or "",
                                host_tax_id=a.get("host-tax-id") or "")
    rows = []
    for a in mgnify_all(f"{MGNIFY_API}/analyses", {"lineage": MGNIFY_ORAL_BIOME}, workers):
        at = a["attributes"]
        sid = rel_id(a, "sample")
        rows.append(dict(
            samples.get(sid, {}), analysis_accession=a["id"],
            experiment_type=at.get("experiment-type") or "",
            pipeline_version=at.get("pipeline-version") or "",
            instrument_model=at.get("instrument-model") or "",
            run_accession=rel_id(a, "run"), sample_accession=sid,
            assembly_accession=rel_id(a, "assembly"), study_accession=rel_id(a, "study")))
    f.write_text(json.dumps(rows))
    return rows


def mgnify_match(row, idx):
    """MGnify analysis -> ENA runs：有 run 按 run 对齐；assembly 分析按 sample 对齐。"""
    if row["run_accession"]:
        r = idx["run"].get(row["run_accession"])
        return ([r], "run_accession") if r else ([], "")
    for k in ("sample_accession", "biosample"):
        if idx["sample"].get(row.get(k)):
            return idx["sample"][row[k]], k
    return [], ""


def step_mgnify(out, workers, refresh):
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    ena = read_tsv(out / "ena_runs.tsv")
    if (out / "qiita_backfill.tsv").exists():
        ena += read_tsv(out / "qiita_backfill.tsv")
    idx = index_runs(ena)
    rows = mgnify_rows(cache, refresh, workers)

    # 回填：MGnify 有、总清单没有的 run / sample
    accs = set()
    for r in rows:
        if not mgnify_match(r, idx)[0]:
            accs.add(r["run_accession"] or r.get("biosample") or r["sample_accession"])
    accs.discard("")
    backfill = []
    if accs:
        log(f"backfill: {len(accs)} MGnify accessions not in catalog")
        known = set(idx["run"])
        backfill = list({r["run_accession"]: annotate(r, "mgnify_backfill")
                         for r in ena_fetch_by_accessions(accs)
                         if r["run_accession"] not in known}.values())
    write_tsv(out / "mgnify_backfill.tsv", backfill, RUN_FIELDS)
    idx = index_runs(ena + backfill)

    for r in rows:
        runs, how = mgnify_match(r, idx)
        r["ena_match"] = how or "none"
        r["in_ena_catalog"] = "yes" if any(x["catalog_source"].startswith("ena") for x in runs) else "no"
        r["ena_run_accessions"] = ";".join(x["run_accession"] for x in runs)
    write_tsv(out / "mgnify_oral_analyses.tsv", rows, MGNIFY_FIELDS)


# ---------------------------------------------------------------- 合并
CATALOG_FIELDS = RUN_FIELDS + [
    "in_qiita", "qiita_sample_id", "qiita_has_deblur_16s", "qiita_deblur_regions",
    "in_mgnify", "mgnify_match_level", "mgnify_analyses", "mgnify_pipeline_versions",
    "mgnify_experiment_types", "mgnify_biome",
]


def step_merge(out):
    runs = {}
    for name in ("ena_runs.tsv", "qiita_backfill.tsv", "mgnify_backfill.tsv"):
        if (out / name).exists():
            for r in read_tsv(out / name):
                runs.setdefault(r["run_accession"], r)

    qiita = {}
    if (out / "qiita_oral_samples.tsv").exists():
        for q in read_tsv(out / "qiita_oral_samples.tsv"):
            for a in split_multi(q["ena_run_accessions"]):
                qiita[a] = q

    by_run, by_sample = defaultdict(list), defaultdict(list)
    if (out / "mgnify_oral_analyses.tsv").exists():
        for m in read_tsv(out / "mgnify_oral_analyses.tsv"):
            if m["run_accession"]:
                by_run[m["run_accession"]].append(m)
            else:  # assembly 分析只挂在 sample 上
                for a in split_multi(m["ena_run_accessions"]):
                    by_sample[a].append(m)

    for acc, r in runs.items():
        q = qiita.get(acc)
        r["in_qiita"] = "yes" if q else "no"
        r["qiita_sample_id"] = q["qiita_sample_id"] if q else ""
        # Deblur 是 16S 扩增子结果，只对 AMPLICON run 有意义
        if q and r.get("library_strategy") == "AMPLICON":
            r["qiita_has_deblur_16s"] = q["has_deblur_16s"]
            r["qiita_deblur_regions"] = q["deblur_regions"]
        ms, level = (by_run[acc], "run") if by_run.get(acc) else (by_sample.get(acc, []), "sample")
        r["in_mgnify"] = "yes" if ms else "no"
        r["mgnify_match_level"] = level if ms else ""
        r["mgnify_analyses"] = ";".join(m["analysis_accession"] for m in ms)
        r["mgnify_pipeline_versions"] = ";".join(sorted({m["pipeline_version"] for m in ms}))
        r["mgnify_experiment_types"] = ";".join(sorted({m["experiment_type"] for m in ms}))
        r["mgnify_biome"] = ";".join(sorted({m["biome"] for m in ms if m["biome"]}))
    rows = list(runs.values())
    write_tsv(out / "oral_catalog.tsv", rows, CATALOG_FIELDS)
    summarize(rows)


def summarize(rows):
    def show(title, counter):
        print(f"\n{title}")
        for k, v in counter.most_common(12):
            print(f"  {k or '(empty)':<40} {v}")
    print(f"\nTotal runs: {len(rows)}   samples: {len({r['sample_accession'] for r in rows})}")
    show("Source catalog_source", Counter(r["catalog_source"] for r in rows))
    show("is_human", Counter(r["is_human"] for r in rows))
    show("library_strategy", Counter(r["library_strategy"] for r in rows))
    show("in_qiita", Counter(r["in_qiita"] for r in rows))
    show("AMPLICON runs with a Qiita Deblur table",
         Counter(r.get("qiita_has_deblur_16s") or "not_in_qiita"
                 for r in rows if r["library_strategy"] == "AMPLICON"))
    show("Qiita Deblur regions", Counter(x for r in rows for x in split_multi(r.get("qiita_deblur_regions"))))
    show("in_mgnify / match level", Counter(f"{r['in_mgnify']}:{r['mgnify_match_level']}" for r in rows))
    show("MGnify pipeline version", Counter(r["mgnify_pipeline_versions"] for r in rows if r["in_mgnify"] == "yes"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ena", "qiita", "mgnify", "merge", "all"])
    ap.add_argument("--out", default="data/external/catalog", help="output dir (default data/external/catalog)")
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests (default 4)")
    ap.add_argument("--refresh", action="store_true", help="ignore cache and download again")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.step not in ("ena", "all") and not (out / "ena_runs.tsv").exists():
        sys.exit(f"{out / 'ena_runs.tsv'} not found; run the ena step first")
    if a.step in ("ena", "all"):
        step_ena(out)
    if a.step in ("qiita", "all"):
        step_qiita(out, a.workers, a.refresh)
    if a.step in ("mgnify", "all"):
        step_mgnify(out, a.workers, a.refresh)
    if a.step in ("merge", "all"):
        step_merge(out)


if __name__ == "__main__":
    main()

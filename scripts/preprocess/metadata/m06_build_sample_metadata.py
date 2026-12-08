#!/usr/bin/env python3
"""Merge metadata into the final tables (items 2-4: backfill, merge and exclusion flags, subject/time point).

Input (data/preprocess/metadata/ and data/external/catalog/):
  samples_std.tsv      step 1 rule-based standardization
  study_info.tsv       step 2 LLM study-level info
  sample_groups.tsv    per-sample groups from m05_label_samples.py (optional, merged if present)
  sample_groups_paper.tsv  output of m07_label_from_papers.py (optional, overrides the previous table per sample)
  sample_attributes.tsv / samples.tsv  subject ID, time point, negative-control hints
  oral_catalog.tsv     run-level fields
  region_inferred.tsv  amplicon region inferred from sequences by s03_infer_region.py (optional, merged into the run table)

Processing:
  backfill  if a sample-level field is empty and the study has a single value for it, use the study value; *_level records sample/study
  subject   host_subject_id and similar -> subject_id (prefixed with the study accession to be unique); raw time point -> timepoint_raw
  flags     qc_flags lists problems; keep=0 means suggested exclusion

Output (data/preprocess/metadata/):
  sample_metadata.tsv  one row per sample
  run_metadata.tsv     one row per run (abundance tables are per run; join this one)
  build_summary.tsv    coverage and exclusion counts

Usage:
  python scripts/preprocess/metadata/m06_build_sample_metadata.py
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402
from m03_standardize_metadata import COUNTRY_ALIAS, is_null  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file, CATALOG as CATALOG_DIR  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
CATALOG = CATALOG_DIR / "oral_catalog.tsv"
csv.field_size_limit(sys.maxsize)

SUBJECT_TAGS = ["host_subject_id", "host subject id", "subject_id", "subjectid_unique", "subjectid",
                "subject", "submitted subject id", "gap_subject_id", "patient_id", "patient",
                "participant_id", "participant", "individual", "host_id", "donor_id", "donor"]
TIME_TAGS = ["timepoint", "time_point", "visit", "host_visit_number", "host_visit", "time", "day",
             "week", "month", "sampling_time", "real_sampling_time", "collection_timestamp"]
STUDY_SITES = {"saliva", "dental_plaque", "subgingival_plaque", "tongue", "supragingival_plaque",
               "oral_mucosa", "tonsil_pharynx", "buccal_mucosa", "oral_rinse", "peri_implant", "gingiva",
               "root_canal", "palate"}
AGE_GROUPS = {"infant", "child", "adolescent", "adult", "elderly"}
# 样本级阴性对照 / 空白 / mock 线索（看标题、alias、样本类型）
CONTROL_RE = re.compile(r"negative[ _-]?control|\bblank\b|\bntc\b|extraction[ _-]?control|kit[ _-]?control|"
                        r"\bmock\b|zymo|\bpcr[ _-]?(neg|control)|water[ _-]?control|\bneg[ _-]?ctrl", re.I)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def split(v):
    return [x.strip() for x in (v or "").split(";") if x.strip()]


def norm_country(c):
    return COUNTRY_ALIAS.get(c.lower(), c)


def load_extra_attrs(path, tags):
    """取个体/时间点属性，以及用于对照判断的 sample_type 类属性。"""
    want = set(tags) | {"sample_type", "qiita_sample_type", "env_medium"}
    out = defaultdict(dict)
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            t = (r["tag"] or "").strip().lower()
            if t in want and not is_null(r["value"]) and t not in out[r["sample_accession"]]:
                out[r["sample_accession"]][t] = r["value"].strip()
    return out


def backfill(r, st):
    """样本级空缺用 study 级单一取值补。"""
    r["body_site_level"] = "sample" if r["body_site"] not in ("", "oral_unspecified") else ""
    sites = [s for s in split(st.get("sample_types")) if s in STUDY_SITES]
    if not r["body_site_level"] and len(sites) == 1 and not split(st.get("non_oral_sites")):
        r["body_site"], r["body_site_level"] = sites[0], "study"
    elif r["body_site"] and not r["body_site_level"]:
        r["body_site_level"] = "sample"          # 仍是 oral_unspecified
    r["age_group_level"] = "sample" if r["age_group"] else ""
    ages = [a for a in split(st.get("age_groups")) if a in AGE_GROUPS]
    if not r["age_group"] and len(ages) == 1:
        r["age_group"], r["age_group_level"] = ages[0], "study"
    r["country_level"] = "sample" if r["country"] else ""
    cs = split(st.get("countries"))
    if not r["country"] and len(cs) == 1:
        r["country"], r["country_level"] = norm_country(cs[0]), "study"


def pick_first(attrs, tags):
    for t in tags:
        if t in attrs:
            return attrs[t], t
    return "", ""


def qc(r, st, sample, attrs):
    hard, soft = [], []
    if r["body_site"] == "non_oral":
        hard.append("non_oral_site")
    if st.get("is_human_oral") == "false":
        hard.append("study_not_human_oral")
    if st.get("sequencing") == "ITS":
        hard.append("its_study")
    text = " ".join([sample.get("title", ""), sample.get("alias", ""), attrs.get("sample_type", ""),
                     attrs.get("qiita_sample_type", ""), attrs.get("env_medium", "")])
    if CONTROL_RE.search(text):
        hard.append("negative_or_mock_control")
    if st.get("population") == "method_or_mock":
        soft.append("method_study")
    if not r["body_site"]:
        soft.append("body_site_missing")
    if not st:
        soft.append("no_study_info")
    return hard, soft


SAMPLE_FIELDS = [
    "sample_accession", "study_accession", "keep", "qc_flags",
    "body_site", "body_site_level", "body_site_raw",
    "host_sex", "age_years", "age_min", "age_max", "age_group", "age_group_level",
    "country", "country_level", "lat", "lon", "collection_date",
    "status", "condition", "group", "label_src",
    "subject_id", "subject_src", "timepoint_raw", "timepoint_src", "n_samples_subject",
    "study_population", "study_diseases", "study_exposures", "study_sequencing", "region_16s",
    "study_longitudinal", "study_is_human_oral", "study_confidence", "disease_raw",
]
RUN_FIELDS = ["run_accession", "sample_accession", "study_accession", "keep", "run_flags",
              "library_strategy", "library_layout", "instrument_platform", "instrument_model",
              "read_count", "base_count", "multi_sample_run", "region_inferred", "region_frac_aligned"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=META,
                    help="old flat metadata dir; default = split layout in scripts/paths.py")
    ap.add_argument("--catalog", type=Path, default=CATALOG)
    a = ap.parse_args()
    m = a.meta

    std = read_tsv(meta_file("samples_std.tsv", m))
    studies = {r["study_accession"]: r for r in read_tsv(meta_file("study_info.tsv", m))}
    samples = {r["sample_accession"]: r for r in read_tsv(meta_file("samples.tsv", m))}
    gpath = meta_file("sample_groups.tsv", m)
    groups = {r["sample_accession"]: r for r in read_tsv(gpath)} if gpath.exists() else {}
    ppath = meta_file("sample_groups_paper.tsv", m)   # 读论文得到的组别优先
    if ppath.exists():
        for r in read_tsv(ppath):   # 论文给出 unknown 时不覆盖已有的确定标注
            if r["status"] != "unknown" or r["sample_accession"] not in groups:
                groups[r["sample_accession"]] = r
    log(f"sample_groups: {len(groups)} rows" if groups else "sample_groups.tsv not found; group columns left empty")
    rpath = meta_file("region_inferred.tsv", m)
    region = {r["run_accession"]: r for r in read_tsv(rpath) if r["status"] == "ok"} if rpath.exists() else {}
    log(f"region_inferred: {len(region)} runs" if region else "region_inferred.tsv not found; region columns left empty")
    attrs = load_extra_attrs(meta_file("sample_attributes.tsv", m), SUBJECT_TAGS + TIME_TAGS)

    runs = []
    with open(a.catalog, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["is_human"] == "yes" and r["library_strategy"] in ("AMPLICON", "WGS"):
                runs.append(r)
    cdate = {}
    for r in runs:
        for s in split(r["sample_accession"]):
            if r["collection_date"] and not is_null(r["collection_date"]):
                cdate.setdefault(s, r["collection_date"])

    out = []
    for r in std:
        acc, st = r["sample_accession"], studies.get(r["study_accession"], {})
        at, g = attrs.get(acc, {}), groups.get(acc, {})
        backfill(r, st)
        subj, ssrc = pick_first(at, SUBJECT_TAGS)
        if not subj and g.get("subject_raw"):
            subj, ssrc = g["subject_raw"], "llm_rule"
        tp, tsrc = pick_first(at, TIME_TAGS)
        if not tp and g.get("timepoint_raw"):
            tp, tsrc = g["timepoint_raw"], "llm_rule"
        hard, soft = qc(r, st, samples.get(acc, {}), at)
        r.update(
            keep=0 if hard else 1, qc_flags=";".join(hard + soft), collection_date=cdate.get(acc, ""),
            status=g.get("status", ""), condition=g.get("condition", ""), group=g.get("group", ""),
            label_src=g.get("label_src", ""),
            subject_id=f"{r['study_accession']}:{subj}" if subj else "", subject_src=ssrc,
            timepoint_raw=tp, timepoint_src=tsrc,
            study_population=st.get("population", ""), study_diseases=st.get("diseases", ""),
            study_exposures=st.get("exposures", ""), study_sequencing=st.get("sequencing", ""),
            region_16s=st.get("region_16s", ""), study_longitudinal=st.get("longitudinal", ""),
            study_is_human_oral=st.get("is_human_oral", ""), study_confidence=st.get("confidence", ""))
        out.append(r)
    per_subj = Counter(r["subject_id"] for r in out if r["subject_id"])
    for r in out:
        r["n_samples_subject"] = per_subj.get(r["subject_id"], "") if r["subject_id"] else ""
    write_tsv(meta_file("sample_metadata.tsv", m), out, SAMPLE_FIELDS)

    keep = {r["sample_accession"]: r["keep"] for r in out}
    rrows = []
    for r in runs:
        ss = split(r["sample_accession"])
        flags = []
        if len(ss) > 1:
            flags.append("multi_sample_run")
        if not ss or ss[0] not in keep:
            flags.append("sample_metadata_missing")
        k = 0 if (len(ss) != 1 or keep.get(ss[0], 1) == 0) else 1
        rrows.append(dict(run_accession=r["run_accession"], sample_accession=";".join(ss),
                          study_accession=r["study_accession"], keep=k, run_flags=";".join(flags),
                          library_strategy=r["library_strategy"], library_layout=r["library_layout"],
                          instrument_platform=r["instrument_platform"], instrument_model=r["instrument_model"],
                          read_count=r["read_count"], base_count=r["base_count"],
                          multi_sample_run=len(ss) if len(ss) > 1 else "",
                          region_inferred=region.get(r["run_accession"], {}).get("region", ""),
                          region_frac_aligned=region.get(r["run_accession"], {}).get("frac_reads_aligned", "")))
    write_tsv(meta_file("run_metadata.tsv", m), rrows, RUN_FIELDS)

    T = len(out)
    summ = []

    def add(name, n, d=T):
        summ.append(dict(item=name, n=n, frac=round(n / d, 4) if d else 0))
    add("samples", T)
    add("keep=1", sum(r["keep"] for r in out))
    for fl, n in Counter(f for r in out for f in r["qc_flags"].split(";") if f).most_common():
        add(f"flag:{fl}", n)
    for fld in ("body_site", "age_group", "country"):
        lv = Counter(r[f"{fld}_level"] for r in out if r[fld] and r[fld] != "oral_unspecified")
        add(f"{fld}:sample", lv["sample"])
        add(f"{fld}:study_backfill", lv["study"])
    add("body_site:oral_unspecified", sum(r["body_site"] == "oral_unspecified" for r in out))
    add("status", sum(1 for r in out if r["status"]))
    for v, n in Counter(r["status"] for r in out if r["status"]).most_common():
        add(f"status:{v}", n)
    add("subject_id", sum(1 for r in out if r["subject_id"]))
    add("subject_with_repeats", sum(1 for r in out if r["n_samples_subject"] not in ("", 1)))
    add("timepoint_raw", sum(1 for r in out if r["timepoint_raw"]))
    longi = [r for r in out if r["study_longitudinal"] == "true"]
    add("longitudinal_samples", len(longi))
    add("longitudinal_with_subject", sum(1 for r in longi if r["subject_id"]), len(longi))
    add("runs", len(rrows), len(rrows))
    add("runs keep=1", sum(r["keep"] for r in rrows), len(rrows))
    write_tsv(meta_file("build_summary.tsv", m), summ, ["item", "n", "frac"])
    for s in summ:
        log(f"{s['item']:32s} {s['n']:>7} ({s['frac']:.1%})")


if __name__ == "__main__":
    main()

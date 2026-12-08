#!/usr/bin/env python3
"""Infer the 16S amplicon region from sequences (item 5).

For each run's {run}.derep.fa.gz, take the N most abundant unique sequences, align them with vsearch to
the E. coli 16S reference (J01859.1, Brosius numbering), take the abundance-weighted median of alignment
start/end, then list the variable regions covered (a region counts at >=50% coverage), e.g. "V3-V4".

Output:
  region_inferred.tsv   one row per run: region, reference coordinates, fraction of reads aligned, median length
  study_region.tsv      main region per study and its share (with --summary)

Usage:
  python scripts/preprocess/s16/s03_infer_region.py --indir /data/w16/16S --out data/preprocess/metadata/region_inferred.tsv
  python scripts/preprocess/s16/s03_infer_region.py --indir work/localtest/16S --out /tmp/region.tsv --workers 4
"""
import argparse
import csv
import gzip
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metadata"))
from m01_build_oral_catalog import http, log, write_tsv  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import EHOMD, META as META_STD  # noqa: E402
REF_URL = "https://www.ebi.ac.uk/ena/browser/api/fasta/J01859.1"
REF = EHOMD / "ecoli_16S_J01859.fa"
# 大肠杆菌编号下的可变区（Chakravorty et al. 2007）
VREGIONS = [("V1", 69, 99), ("V2", 137, 242), ("V3", 433, 497), ("V4", 576, 682), ("V5", 822, 879),
            ("V6", 986, 1043), ("V7", 1117, 1173), ("V8", 1243, 1294), ("V9", 1435, 1465)]
SIZE_RE = re.compile(r";size=(\d+)")
FIELDS = ["run_accession", "region", "ref_start", "ref_end", "frac_reads_aligned", "median_len",
          "n_uniq_used", "total_reads", "status"]


def ensure_ref():
    if not REF.exists():
        REF.parent.mkdir(parents=True, exist_ok=True)
        REF.write_text(http("GET", REF_URL).text)
        log(f"downloaded reference -> {REF}")
    return REF


def top_uniques(path, n):
    """读 derep.fa.gz，返回 [(id, seq, size)]，按 size 降序取前 n 条，以及总 reads 数。"""
    recs, total, hid, seq = [], 0, None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if hid is not None:
                    recs.append((hid, "".join(seq)))
                hid, seq = line[1:].strip(), []
            else:
                seq.append(line.strip())
        if hid is not None:
            recs.append((hid, "".join(seq)))
    out = []
    for h, s in recs:
        m = SIZE_RE.search(h)
        sz = int(m.group(1)) if m else 1
        total += sz
        out.append((h, s, sz))
    out.sort(key=lambda x: -x[2])
    return out[:n], total


def wmedian(pairs):
    """pairs: [(value, weight)]"""
    pairs = sorted(pairs)
    half, acc = sum(w for _, w in pairs) / 2, 0
    for v, w in pairs:
        acc += w
        if acc >= half:
            return v
    return pairs[-1][0] if pairs else None


def call_region(start, end):
    hit = [name for name, lo, hi in VREGIONS
           if min(end, hi) - max(start, lo) + 1 >= 0.5 * (hi - lo + 1)]
    if not hit:   # 短片段（如 454 V6 标签）：取重叠比例最高的区，标 partial
        ov = [(min(end, hi) - max(start, lo) + 1) / (hi - lo + 1) for _, lo, hi in VREGIONS]
        best = max(range(len(ov)), key=ov.__getitem__)
        return f"{VREGIONS[best][0]}(partial)" if ov[best] >= 0.2 else "none"
    if len(hit) >= 8:
        return "full-length"
    return hit[0] if len(hit) == 1 else f"{hit[0]}-{hit[-1]}"


def infer_one(args):
    path, vsearch, ref, n = args
    run = Path(path).name.split(".")[0]
    row = dict(run_accession=run, region="", ref_start="", ref_end="", frac_reads_aligned="",
               median_len="", n_uniq_used=0, total_reads=0, status="ok")
    try:
        top, total = top_uniques(path, n)
    except (OSError, EOFError) as e:
        row["status"] = f"read_error: {e}"
        return row
    row.update(n_uniq_used=len(top), total_reads=total)
    if not top:
        row["status"] = "empty"
        return row
    used = sum(s for _, _, s in top)
    row["median_len"] = wmedian([(len(q), s) for _, q, s in top])
    with tempfile.TemporaryDirectory() as td:
        q, uo = Path(td) / "q.fa", Path(td) / "hits.tsv"
        q.write_text("".join(f">u{i};size={s}\n{seq}\n" for i, (_, seq, s) in enumerate(top)))
        cmd = [vsearch, "--usearch_global", str(q), "--db", str(ref), "--id", "0.5", "--strand", "both",
               "--maxaccepts", "1", "--maxrejects", "0", "--threads", "1", "--quiet",
               "--userout", str(uo), "--userfields", "query+tilo+tihi"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            row["status"] = f"vsearch_error: {p.stderr.strip()[:200]}"
            return row
        hits = []
        for line in uo.read_text().splitlines():
            qid, lo, hi = line.split("\t")
            hits.append((int(lo), int(hi), int(SIZE_RE.search(qid).group(1))))
    if not hits:
        row.update(status="no_16S_hit", frac_reads_aligned=0)
        return row
    aligned = sum(w for _, _, w in hits)
    s, e = wmedian([(lo, w) for lo, _, w in hits]), wmedian([(hi, w) for _, hi, w in hits])
    row.update(ref_start=s, ref_end=e, region=call_region(s, e),
               frac_reads_aligned=round(aligned / used, 3))
    if aligned / used < 0.5:
        row["status"] = "low_16S_fraction"
    return row


def summarize(rows, run_meta, out):
    study = {}
    if run_meta and Path(run_meta).exists():
        with open(run_meta, encoding="utf-8", newline="") as f:
            study = {r["run_accession"]: r["study_accession"]
                     for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
    by = defaultdict(Counter)
    for r in rows:
        if r["status"] == "ok":
            by[study.get(r["run_accession"], "?")][r["region"]] += 1
    srows = []
    for st, c in sorted(by.items()):
        reg, n = c.most_common(1)[0]
        srows.append(dict(study_accession=st, region_main=reg, frac_main=round(n / sum(c.values()), 3),
                          n_runs=sum(c.values()), all_regions="; ".join(f"{k} ({v})" for k, v in c.most_common())))
    write_tsv(out, srows, ["study_accession", "region_main", "frac_main", "n_runs", "all_regions"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", type=Path, required=True, help="dir with *.derep.fa.gz")
    ap.add_argument("--out", type=Path, default=META_STD / "region_inferred.tsv")
    ap.add_argument("--vsearch", default=None, help="vsearch path (default: PATH or the oralstream env)")
    ap.add_argument("--top", type=int, default=200, help="number of most abundant unique sequences per run")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--run-meta", default=str(META_STD / "run_metadata.tsv"),
                    help="maps runs to studies, to write study_region.tsv")
    a = ap.parse_args()

    from s01_stream_pipeline import DEFAULT_BIN  # 与流程共用 vsearch
    vs = a.vsearch or (str(DEFAULT_BIN / "vsearch") if (DEFAULT_BIN / "vsearch").exists() else "vsearch")
    ref = ensure_ref()
    done = {}
    if a.out.exists():   # 断点续跑：已有结果的 run 跳过
        with open(a.out, encoding="utf-8", newline="") as f:
            done = {r["run_accession"]: r for r in csv.DictReader(f, delimiter="\t")}
    files = [p for p in sorted(a.indir.glob("*.derep.fa.gz")) if p.name.split(".")[0] not in done]
    log(f"{len(files)} new files, {len(done)} already done")
    rows = list(done.values())
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(infer_one, [(str(p), vs, str(ref), a.top) for p in files],
                                     chunksize=16), 1):
            rows.append(r)
            if i % 2000 == 0:
                write_tsv(a.out, rows, FIELDS)
    write_tsv(a.out, rows, FIELDS)
    log("status", dict(Counter(r["status"].split(":")[0] for r in rows)))
    log("region", dict(Counter(r["region"] for r in rows if r["status"] == "ok").most_common(10)))
    summarize(rows, a.run_meta, a.out.with_name("study_region.tsv"))


if __name__ == "__main__":
    main()

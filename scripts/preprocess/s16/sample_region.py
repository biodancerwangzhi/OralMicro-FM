#!/usr/bin/env python3
"""Local sampled version of item 5: sample a few runs per 16S study, download only the start of each fastq,
merge/filter/dereplicate with the same parameters as the pipeline, and infer the amplicon region, giving a
study-level region without waiting for the full server results.

Each run reads only the first --reads reads (streamed decompression; curl stops once enough is read);
intermediate files go to a temp dir and are deleted after use.

Output:
  region_sampled.tsv        one row per run (same fields as region_inferred.tsv, plus study, mode)
  study_region_sampled.tsv  main region per study and its consistency

Usage:
  python scripts/preprocess/s16/sample_region.py --per-study 3 --workers 8
  python scripts/preprocess/s16/sample_region.py --studies PRJNA1,PRJEB2 --out /tmp/r.tsv
"""
import argparse
import csv
import gzip
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metadata"))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402
from s03_infer_region import FIELDS, ensure_ref, infer_one  # noqa: E402
from s01_stream_pipeline import DEFAULT_BIN, _num, pick_fastq  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file, CATALOG as CATALOG_DIR  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
OUT_FIELDS = ["study_accession"] + FIELDS + ["mode", "merge_rate"]


def tool(name):
    p = DEFAULT_BIN / name
    return str(p) if p.exists() else name


def head_fastq(url, dest, n_reads, timeout, tries=4):
    """流式下载并解压，只写前 n_reads 条完整记录；返回 (条数, curl 报错)。失败按退避重试。"""
    err = ""
    for k in range(tries):
        n, err = _head_once(url, dest, n_reads, timeout)
        if n:
            return n, ""
        time.sleep(5 * 2 ** k + random.random() * 5)
    return 0, err


def _head_once(url, dest, n_reads, timeout):
    cmd = ["curl", "-sS", "-L", "--fail", "--connect-timeout", "30", "--max-time", str(timeout), url]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    try:
        with gzip.open(p.stdout, "rt", errors="replace") as fin, open(dest, "w") as fout:
            rec = []
            for line in fin:
                rec.append(line)
                if len(rec) == 4:
                    fout.writelines(rec)
                    rec, n = [], n + 1
                    if n >= n_reads:
                        break
    except (EOFError, OSError):   # 截断的 gzip 尾部：保留已读完整记录
        pass
    finally:
        p.kill()
        err = p.stderr.read().decode(errors="replace").strip()[-150:]
        p.wait()
    return n, err


def truncate_fastq(path, n):
    tmp = path.with_suffix(".cut")
    with open(path) as fin, open(tmp, "w") as fout:
        for i, line in enumerate(fin):
            if i >= 4 * n:
                break
            fout.write(line)
    tmp.replace(path)


def run_vsearch(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[-200:])
    return p.stderr


def process_run(r, a, vs, ref):
    """下载开头一段 → 合并/过滤/去重（同 stream_pipeline 参数）→ infer_one。"""
    row = dict(run_accession=r["run_accession"], status="")
    urls, _, _ = pick_fastq(r["fastq_ftp"], r["fastq_md5"])
    if not urls:
        return dict(row, status="no_fastq")
    with tempfile.TemporaryDirectory(dir=a.tmp) as td:
        td = Path(td)
        fq = []
        for i, u in enumerate(urls):
            url = u if u.startswith(("http", "ftp://")) else f"https://{u}"
            dest = td / f"r{i + 1}.fq"
            n, err = head_fastq(url, dest, a.reads, a.timeout)
            if n == 0:
                return dict(row, status=f"download_failed: {err}"[:200])
            fq.append(dest)
        mode, mrate, reads = "single", "", fq[0]
        try:
            if len(fq) == 2:
                n = min(sum(1 for _ in open(f)) // 4 for f in fq)
                for f in fq:
                    truncate_fastq(f, n)
                merged = td / "merged.fq"
                err = run_vsearch([vs, "--fastq_mergepairs", str(fq[0]), "--reverse", str(fq[1]),
                                   "--fastqout", str(merged), "--fastq_allowmergestagger",
                                   "--fastq_qmax", "93", "--fastq_qmaxout", "93", "--threads", "1"])
                pairs = _num(r"(\d+)\s+Pairs", err) or 0
                nm = _num(r"(\d+)\s+Merged", err) or 0
                mrate = round(nm / pairs, 3) if pairs else 0
                if pairs and nm / pairs >= a.min_merge_rate:
                    reads, mode = merged, "merged"
                else:
                    mode = "R1_only"
            filt = td / "filt.fa"
            run_vsearch([vs, "--fastq_filter", str(reads), "--fastaout", str(filt),
                         "--fastq_maxee", str(a.maxee), "--fastq_minlen", str(a.minlen),
                         "--fastq_maxns", "0", "--fastq_qmax", "93", "--threads", "1"])
            derep = td / f"{r['run_accession']}.derep.fa"
            run_vsearch([vs, "--derep_fulllength", str(filt), "--output", str(derep), "--sizeout",
                         "--relabel_sha1", "--fasta_width", "0", "--threads", "1"])
            with open(derep, "rb") as fi, gzip.open(str(derep) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
        except (RuntimeError, OSError, StopIteration) as e:
            return dict(row, status=f"vsearch_error: {e}"[:200])
        res = infer_one((str(derep) + ".gz", vs, str(ref), a.top))
    return dict(res, mode=mode, merge_rate=mrate)


def pick_runs(a):
    """每个 study 从不同样本里随机抽 --per-study 个 keep=1 的 AMPLICON run。"""
    keep = {}
    with open(meta_file("run_metadata.tsv", META), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["keep"] == "1" and r["library_strategy"] == "AMPLICON":
                keep[r["run_accession"]] = r["study_accession"]
    by = defaultdict(list)
    with open(a.catalog, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            st = keep.get(r["run_accession"])
            if st and r["fastq_ftp"] and int(r["read_count"] or 0) >= 1000:
                by[st].append(r)
    want = set(a.studies.split(",")) if a.studies else None
    rng, out = random.Random(a.seed), []
    for st in sorted(by):
        if want and st not in want:
            continue
        rs = by[st][:]
        rng.shuffle(rs)
        seen = set()
        for r in rs:
            if r["sample_accession"] not in seen:
                seen.add(r["sample_accession"])
                out.append(dict(r, study_accession=st))
            if len(seen) >= a.per_study:
                break
    return out


def summarize(rows, out):
    """study 级：主要区段、抽到的 run 中的一致比例，并与元数据里写的 region_16s 对照。"""
    declared = {}
    with open(meta_file("sample_metadata.tsv", META), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["region_16s"]:
                declared.setdefault(r["study_accession"], Counter())[r["region_16s"]] += 1
    by = defaultdict(list)
    for r in rows:
        by[r["study_accession"]].append(r)
    srows = []
    for st, rs in sorted(by.items()):
        ok = [r["region"] for r in rs if r["status"] == "ok"]
        c = Counter(ok)
        reg, n = c.most_common(1)[0] if c else ("", 0)
        dec = declared[st].most_common(1)[0][0] if st in declared else ""
        srows.append(dict(
            study_accession=st, region_main=reg, n_ok=len(ok), n_tried=len(rs),
            frac_main=round(n / len(ok), 3) if ok else "", all_regions="; ".join(f"{k} ({v})" for k, v in c.most_common()),
            modes="; ".join(f"{k} ({v})" for k, v in Counter(r.get("mode", "") for r in rs if r["status"] == "ok").items()),
            declared=dec, agrees=("" if not dec or not reg else "yes" if dec == reg.replace("(partial)", "") else "no"),
            fail="; ".join(f"{k} ({v})" for k, v in Counter(r["status"].split(":")[0] for r in rs if r["status"] != "ok").items())))
    write_tsv(out, srows, ["study_accession", "region_main", "frac_main", "n_ok", "n_tried", "all_regions",
                           "modes", "declared", "agrees", "fail"])
    return srows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", default=str(CATALOG_DIR / "ena_runs.tsv"))
    ap.add_argument("--out", type=Path, default=meta_file("region_sampled.tsv", META))
    ap.add_argument("--per-study", type=int, default=3)
    ap.add_argument("--reads", type=int, default=5000, help="reads to read from the start of each run")
    ap.add_argument("--studies", default="", help="comma-separated; only these studies")
    ap.add_argument("--limit", type=int, default=0, help="only the first N runs (for testing)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tmp", default=None, help="temp dir (default: system temp dir)")
    ap.add_argument("--min-merge-rate", type=float, default=0.5)
    ap.add_argument("--maxee", type=float, default=1.0)
    ap.add_argument("--minlen", type=int, default=50)
    a = ap.parse_args()

    vs, ref = tool("vsearch"), ensure_ref()
    todo = pick_runs(a)
    done = {}
    if a.out.exists():   # 断点续跑
        with open(a.out, encoding="utf-8", newline="") as f:
            done = {r["run_accession"]: r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                    if not r["status"].startswith("download_failed")}
    todo = [r for r in todo if r["run_accession"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    log(f"{len({r['study_accession'] for r in todo})} studies, {len(todo)} runs to do, {len(done)} done")
    rows = list(done.values())
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process_run, r, a, vs, ref): r for r in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r = futs[fu]
            try:
                res = fu.result()
            except Exception as e:   # noqa: BLE001  单个 run 出错不影响整体
                res = dict(run_accession=r["run_accession"], status=f"error: {e}"[:200])
            rows.append(dict(res, study_accession=r["study_accession"]))
            if i % 50 == 0:
                write_tsv(a.out, rows, OUT_FIELDS)
                log(f"{i}/{len(todo)}", dict(Counter(x["status"].split(":")[0] for x in rows)))
    write_tsv(a.out, rows, OUT_FIELDS)
    log("status", dict(Counter(r["status"].split(":")[0] for r in rows)))
    srows = summarize(rows, a.out.with_name("study_region_sampled.tsv"))
    log("study region", dict(Counter(s["region_main"] for s in srows).most_common(12)))
    log("agrees with declared", dict(Counter(s["agrees"] for s in srows)))


if __name__ == "__main__":
    main()

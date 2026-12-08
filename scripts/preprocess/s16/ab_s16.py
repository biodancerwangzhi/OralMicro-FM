#!/usr/bin/env python3
"""A/B test of WGS 16S speed-ups (reads/writes only under --work; production results and state db untouched).

test1  vsearch parameters: rerun alignment on existing production WGS16S/{run}.16S.fa.gz,
       compare CPU time and table differences between base (production) and --maxrejects 32/16/8.
test2  bbduk before deacon: S3 download -> fasterq-dump -> bbduk (raw reads)
       -> deacon (only the recruited 16S reads) -> vsearch (production parameters), compared with production.

Usage (Lightsail, biodancer):
  nice -n 15 python3 scripts/preprocess/s16/ab_s16.py --work /work/abtest --runs1 R1,R2 --runs2 R3,R4
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s01_stream_pipeline as sp  # noqa: E402

H = Path.home()
VS_BASE = ["--maxaccepts", "10", "--maxrejects", "64"]
VARIANTS = {"base": VS_BASE, "rej32": ["--maxaccepts", "10", "--maxrejects", "32"],
            "rej16": ["--maxaccepts", "10", "--maxrejects", "16"],
            "rej8": ["--maxaccepts", "10", "--maxrejects", "8"]}


def vsearch(fa, wd, a, extra, timings, stage):
    hits = wd / f"hits_{stage}.tsv"
    sp.run_cmd(["vsearch", "--usearch_global", str(fa), "--db", a.homd_fasta,
                "--id", "0.90", "--strand", "both", "--query_cov", "0.8", *extra,
                "--top_hits_only", "--threads", str(a.threads), "--userout", str(hits),
                "--userfields", "query+target+id+alnlen", "--quiet"], timings, stage)
    spc, gen, cs = sp.classify_hits(hits, sp.homd_tax(a.homd_tax))
    sp.rm(hits)
    return spc, gen, cs


def profile_from(spc, gen):
    """species 层（hmt）与 genus 层（种级计数并到属 + 仅属级）两个计数字典。"""
    s = {h: c for (h, g, nm), c in spc.items()}
    g = dict(gen)
    for (h, gg, nm), c in spc.items():
        g[gg] = g.get(gg, 0) + c
    return s, g


def profile_prod(run, out):
    s, g = {}, {}
    with open(out / "WGS16S" / f"{run}.s16.tsv") as f:
        next(f)
        for line in f:
            lv, h, gg, nm, c = line.rstrip("\n").split("\t")
            c = int(c)
            if lv == "species":
                s[h] = s.get(h, 0) + c
            g[gg] = g.get(gg, 0) + c
    return s, g


def bc(x, y):
    tx, ty = sum(x.values()), sum(y.values())
    if not tx or not ty:
        return None
    keys = set(x) | set(y)
    return round(sum(abs(x.get(k, 0) / tx - y.get(k, 0) / ty) for k in keys) / 2, 4)


def compare(run, out, spc, gen):
    ps, pg = profile_prod(run, out)
    ts, tg = profile_from(spc, gen)
    return {"bc_species": bc(ps, ts), "bc_genus": bc(pg, tg),
            "species_prod": sum(ps.values()), "species_test": sum(ts.values()),
            "genus_total_prod": sum(pg.values()), "genus_total_test": sum(tg.values())}


def cpu(t, k):
    return round(t.get(k, {}).get("cpu", 0), 1)


def wall(t, k):
    return round(t.get(k, {}).get("wall", 0), 1)


def test1(run, a, out, log):
    wd = Path(a.work) / "t1" / run
    sp.rm(wd)
    wd.mkdir(parents=True)
    fa = out / "WGS16S" / f"{run}.16S.fa.gz"
    for name, extra in VARIANTS.items():
        t = {}
        spc, gen, cs = vsearch(fa, wd, a, extra, t, name)
        rec = {"test": 1, "run": run, "variant": name, "cpu": cpu(t, name), "wall": wall(t, name),
               **compare(run, out, spc, gen)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
    sp.rm(wd)


def test2(row, a, out, log):
    run = row["run"]
    wd = Path(a.work) / "t2" / run
    sp.rm(wd)
    wd.mkdir(parents=True)
    t = {}
    (sra,) = sp.download_s3(row, wd, t, a)
    fqs = sp.sra_to_fastq(row, sra, wd, t, a)
    m = [wd / "m_1.fq", wd / "m_2.fq"]
    cmd = ["bbduk.sh", f"-Xmx{a.bbduk_mem}", f"in1={fqs[0]}", f"ref={a.homd_fasta}",
           "k=31", f"outm1={m[0]}", f"threads={a.threads}"]
    if len(fqs) == 2:
        cmd[3:3] = [f"in2={fqs[1]}"]
        cmd += [f"outm2={m[1]}"]
    err = sp.run_cmd(cmd, t, "bbduk_raw")
    recruited_raw = sp._num(r"Contaminants:\s+(\d+) reads", err)
    sp.rm(*fqs)
    c = [wd / "c_1.fq", wd / "c_2.fq"]
    summ = wd / "deacon.json"
    cmd = ["deacon", "filter", "-d", a.deacon_index, str(m[0])]
    if len(fqs) == 2:
        cmd += [str(m[1])]
    cmd += ["-o", str(c[0]), "-s", str(summ), "-t", str(a.threads), "-q"]
    if len(fqs) == 2:
        cmd += ["-O", str(c[1])]
    sp.run_cmd(cmd, t, "deacon_small")
    d = json.loads(summ.read_text())
    fa = wd / f"{run}.16S.fa.gz"
    n = sp.fq_to_fa_gz([p for p in c if p.exists()], fa)
    spc, gen, cs = vsearch(fa, wd, a, VS_BASE, t, "vsearch")
    prod_s = json.loads(row["stats"] or "{}")
    prod_t = json.loads(row["timings"] or "{}")
    pd = prod_s.get("deacon", {})
    host = 1 - pd["seqs_out"] / pd["seqs_in"] if pd.get("seqs_in") else None
    rec = {"test": 2, "run": run, "layout": row["layout"], "gbp": round(row["bases"] / 1e9, 2),
           "recruited_raw": recruited_raw, "kept_after_deacon": d.get("seqs_out"), "fa_reads": n,
           "recruited_prod": prod_s.get("s16_recruited"),
           "host_frac_prod": host and round(host, 3),
           "new_wall": {k: wall(t, k) for k in ("fasterq_dump", "bbduk_raw", "deacon_small", "vsearch")},
           "new_cpu": {k: cpu(t, k) for k in ("fasterq_dump", "bbduk_raw", "deacon_small", "vsearch")},
           "prod_wall": {k: wall(prod_t, k) for k in ("fasterq_dump", "host_filter", "bbduk", "vsearch")},
           "prod_cpu": {k: cpu(prod_t, k) for k in ("fasterq_dump", "host_filter", "bbduk", "vsearch")},
           **compare(run, out, spc, gen)}
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(rec, flush=True)
    sp.rm(wd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--out", default="/data/wgs")
    p.add_argument("--runs1", default="")
    p.add_argument("--runs2", default="")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--deacon-index", default="/data/idx/panhuman-1.k31w15.idx")
    p.add_argument("--bbduk-mem", default="4g")
    p.add_argument("--max-time", type=int, default=0)
    p.add_argument("--homd-fasta", default=str(sp.HOMD_FASTA))
    p.add_argument("--homd-tax", default=str(sp.HOMD_TAX))
    a = p.parse_args()
    env = H / "micromamba" / "root" / "envs"
    os.environ["PATH"] = f"{env}/oralstream/bin:{os.environ['PATH']}:{env}/s16/bin"
    out = Path(a.out)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{out}/state.sqlite?mode=ro", uri=True, timeout=60)
    con.row_factory = sqlite3.Row
    with open(Path(a.work) / "results.jsonl", "a") as log:
        for run in filter(None, a.runs1.split(",")):
            test1(run, a, out, log)
        for run in filter(None, a.runs2.split(",")):
            row = dict(con.execute("select * from runs where run=?", (run,)).fetchone())
            try:
                test2(row, a, out, log)
            except Exception as e:
                print(f"[test2] {run} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    print("ALL DONE", time.strftime("%m-%d %H:%M"), flush=True)


if __name__ == "__main__":
    main()

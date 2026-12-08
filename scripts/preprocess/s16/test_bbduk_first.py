#!/usr/bin/env python3
"""Rerun finished WGS runs with the new stream_pipeline.process_wgs (bbduk before deacon) and compare with production.
Reads/writes only under --work; state db read-only; production results untouched.

Usage (Lightsail, biodancer):
  nice -n 15 python3 scripts/preprocess/s16/test_bbduk_first.py --pipeline /work/abtest/new/stream_pipeline.py \\
      --work /work/abtest/new --runs DRR503023,DRR588603
"""
import argparse
import importlib.util
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_s16  # noqa: E402  只用它的 compare（读生产 s16.tsv）

H = Path.home()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pipeline", required=True, help="s01_stream_pipeline.py to test")
    p.add_argument("--work", required=True)
    p.add_argument("--out", default="/data/wgs")
    p.add_argument("--runs", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--deacon-index", default="/data/idx/panhuman-1.k31w15.idx")
    a0 = p.parse_args()
    spec = importlib.util.spec_from_file_location("sp_new", a0.pipeline)
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    env = H / "micromamba" / "root" / "envs"
    os.environ["PATH"] = f"{env}/oralstream/bin:{os.environ['PATH']}:{env}/s16/bin"
    a = argparse.Namespace(threads=a0.threads, deacon_index=a0.deacon_index, wgs_stop="s16",
                           bbduk_mem="4g", homd_fasta=str(sp.HOMD_FASTA), homd_tax=str(sp.HOMD_TAX),
                           max_time=0, source="s3first")
    work = Path(a0.work)
    tout = work / "out"
    work.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{a0.out}/state.sqlite?mode=ro", uri=True, timeout=60)
    con.row_factory = sqlite3.Row
    with open(work / "results.jsonl", "a") as log:
        for run in a0.runs.split(","):
            row = dict(con.execute("select * from runs where run=?", (run,)).fetchone())
            wd = work / "wd" / run
            sp.rm(wd)
            wd.mkdir(parents=True)
            t = {}
            try:
                files, _ = sp.fetch(row, wd, t, a)
                if len(files) == 1 and files[0].suffix == ".sra":
                    files = sp.sra_to_fastq(row, files[0], wd, t, a)
                stats = sp.process_wgs(row, files, wd, tout, t, a)
            except Exception as e:
                print(f"[test] {run} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
                sp.rm(wd)
                continue
            new_s, new_g = ab_s16.profile_prod(run, tout)
            old_s, old_g = ab_s16.profile_prod(run, Path(a0.out))
            prod_t = json.loads(row["timings"] or "{}")
            rec = {"run": run, "layout": row["layout"], "gbp": round(row["bases"] / 1e9, 2),
                   "bc_species": ab_s16.bc(old_s, new_s), "bc_genus": ab_s16.bc(old_g, new_g),
                   "species_prod": sum(old_s.values()), "species_new": sum(new_s.values()),
                   "genus_total_prod": sum(old_g.values()), "genus_total_new": sum(new_g.values()),
                   "recruited_new": stats.get("s16_recruited"),
                   "new_wall": {k: ab_s16.wall(t, k) for k in ("fasterq_dump", "bbduk", "host_filter", "vsearch")},
                   "prod_wall": {k: ab_s16.wall(prod_t, k) for k in ("fasterq_dump", "host_filter", "bbduk", "vsearch")}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            sp.rm(wd)
    print("ALL DONE", time.strftime("%m-%d %H:%M"), flush=True)


if __name__ == "__main__":
    main()

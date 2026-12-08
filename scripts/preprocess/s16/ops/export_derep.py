#!/usr/bin/env python3
"""Pack derep results of the N earliest finished 16S runs into a zip (ZIP_STORED; .gz is already compressed).

Usage: python3 export_derep.py --n 20000 --out /data/export/derep_b01.zip [--dry-run]
       python3 export_derep.py --n 20000 --full --exclude b01.runs.tsv --out /data/export/derep_b02.zip
Also writes <zip>.runs.tsv: run, study, updated, bytes, for checking locally.
"""
import argparse
import os
import sqlite3
import sys
import time
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", default="/data/w16/state.sqlite")
    p.add_argument("--derep", default="/data/w16/16S")
    p.add_argument("--meta", default=str(Path.home() / "OralMicro-FM/data/preprocess/metadata/run_metadata.tsv"))
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--out", required=True)
    p.add_argument("--exclude", action="append", default=[], metavar="RUNS_TSV",
                   help="runs.tsv of earlier batches; their runs are not exported again (repeatable)")
    p.add_argument("--full", action="store_true", help="do not export if fewer than --n new runs (exit code 3)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    con = sqlite3.connect(f"file:{a.state}?mode=ro", uri=True, timeout=60)
    # 排除之前批次已导出的 run（各批 runs.tsv 的第一列），按完成时间顺延取下一批
    done_before = set()
    for path in a.exclude:
        with open(path) as f:
            next(f, None)
            done_before.update(line.split("\t", 1)[0] for line in f if line.strip())
    rows = [r for r in con.execute("SELECT run, updated FROM runs WHERE status='done' AND type='16S' "
                                   "ORDER BY updated, run").fetchall() if r[0] not in done_before][:a.n]
    con.close()
    print(f"excluded {len(done_before)} runs from previous batches", flush=True)
    if a.full and len(rows) < a.n:
        print(f"only {len(rows)} new runs (< {a.n}), less than one batch, skipping", flush=True)
        return 3

    study = {}
    if os.path.exists(a.meta):
        with open(a.meta) as f:
            hdr = f.readline().rstrip("\n").split("\t")
            ir = hdr.index("run_accession") if "run_accession" in hdr else 0
            ist = hdr.index("study_accession") if "study_accession" in hdr else None
            for line in f:
                x = line.rstrip("\n").split("\t")
                if ist is not None and len(x) > ist:
                    study[x[ir]] = x[ist]

    files, missing, total = [], 0, 0
    for run, upd in rows:
        fp = Path(a.derep) / f"{run}.derep.fa.gz"
        if fp.exists():
            sz = fp.stat().st_size
            files.append((run, upd, sz, fp))
            total += sz
        else:
            missing += 1
    print(f"selected {len(rows)} runs, files {len(files)}, missing {missing}, "
          f"{total / 1e9:.2f} GB, studies {len({study.get(r, '') for r, *_ in files})}", flush=True)
    if a.dry_run:
        return

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.part")
    with open(str(out) + ".runs.tsv", "w") as fo:
        fo.write("run\tstudy\tupdated\tbytes\n")
        for run, upd, sz, _ in files:
            fo.write(f"{run}\t{study.get(run, '')}\t{upd}\t{sz}\n")
    t0 = time.time()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        z.write(str(out) + ".runs.tsv", "runs.tsv")
        for i, (run, _, _, fp) in enumerate(files, 1):
            z.write(fp, f"16S/{fp.name}")
            if i % 2000 == 0:
                print(f"{i}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    tmp.replace(out)
    print(f"done {out} {out.stat().st_size / 1e9:.2f} GB {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())

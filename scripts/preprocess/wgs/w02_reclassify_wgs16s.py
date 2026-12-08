#!/usr/bin/env python3
"""Reclassify metagenomic 16S reads with the amplicon-table thresholds (s01 {run}.16S.fa.gz -> new {run}.s16.tsv).

s01 WGS rules: >=99% for species, >=97% for genus; amplicon tables (s02): >=98.5% species, >=94.5% genus.
Only the thresholds change, the decision rule is the same: per read pair take the top-identity hits (ties kept);
>=species_id and all tied hits the same HMT -> species; >=genus_id and the same genus -> genus; otherwise not counted.
vsearch search parameters are identical to s01 (--id 0.90, strand both, query_cov 0.8, maxaccepts 10, maxrejects 64,
top_hits_only), so --species-id 99 --genus-id 97 reproduces s01 run by run and any change comes only from the thresholds.
Amplicon genera come mainly from sintax (confidence 0.8); sintax is not used here, only the best hit, so this still differs from s02.

Output OUT/WGS16S/{run}.s16.tsv (same format as s01) and OUT/stats.tsv; existing runs are skipped, resumable.
Then merge with w01_merge_wgs16s.py --out OUT.

Usage:
  python3 w02_reclassify_wgs16s.py --src /data/wgs/WGS16S --out ~/wgs_reclass --workers 4 --threads 2
  python3 w02_reclassify_wgs16s.py ... --runs runs.txt --limit 20      # trial run
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s16"))
from s01_stream_pipeline import DEFAULT_BIN, HOMD_FASTA, HOMD_TAX, homd_tax  # noqa: E402


def classify(hits, tax, sp_id, gen_id):
    best = {}
    for line in open(hits):
        q, t, i = line.rstrip("\n").split("\t")[:3]
        i = float(i)
        cur = best.get(q)
        if cur is None or i > cur[0]:
            best[q] = [i, {t}]
        elif i == cur[0]:
            cur[1].add(t)
    sp, gen = {}, {}
    for i, ts in best.values():
        info = [tax[t] for t in ts if t in tax]
        if not info:
            continue
        if i >= sp_id and len({x[0] for x in info}) == 1:
            k = info[0]
            sp[k] = sp.get(k, 0) + 1
        elif i >= gen_id and len({x[1] for x in info}) == 1:
            gen[info[0][1]] = gen.get(info[0][1], 0) + 1
    return sp, gen, len(best)


def one(run, a):
    dst = Path(a.out) / "WGS16S" / f"{run}.s16.tsv"
    if dst.exists():
        return run, None
    wd = Path(a.work) / run
    wd.mkdir(parents=True, exist_ok=True)
    hits = wd / "hits.tsv"
    t0 = time.time()
    subprocess.run([str(Path(a.bin) / "vsearch"), "--usearch_global", str(Path(a.src) / f"{run}.16S.fa.gz"),
                    "--db", a.homd_fasta, "--id", "0.90", "--strand", "both", "--query_cov", "0.8",
                    "--maxaccepts", "10", "--maxrejects", "64", "--top_hits_only",
                    "--threads", str(a.threads), "--userout", str(hits),
                    "--userfields", "query+target+id+alnlen", "--quiet"], check=True)
    wall = time.time() - t0
    sp, gen, n_hit = classify(hits, homd_tax(a.homd_tax), a.species_id, a.genus_id)
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("level\thmt\tgenus\tname\tcount\n")
        for (h, g, nm), c in sorted(sp.items(), key=lambda x: -x[1]):
            f.write(f"species\t{h}\t{g}\t{nm}\t{c}\n")
        for g, c in sorted(gen.items(), key=lambda x: -x[1]):
            f.write(f"genus\t\t{g}\t{g}\t{c}\n")
    tmp.replace(dst)
    hits.unlink()
    wd.rmdir()
    return run, (round(wall, 1), n_hit, sum(sp.values()), sum(gen.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="s01 OUT/WGS16S (contains {run}.16S.fa.gz)")
    p.add_argument("--out", required=True)
    p.add_argument("--work", default="")
    p.add_argument("--runs", default="", help="only these runs (one per line)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--species-id", type=float, default=98.5)
    p.add_argument("--genus-id", type=float, default=94.5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bin", default=str(DEFAULT_BIN))
    p.add_argument("--homd-fasta", default=str(HOMD_FASTA))
    p.add_argument("--homd-tax", default=str(HOMD_TAX))
    a = p.parse_args()
    a.work = a.work or str(Path(a.out) / "tmp")
    (Path(a.out) / "WGS16S").mkdir(parents=True, exist_ok=True)
    if a.runs:
        runs = [l.strip() for l in open(a.runs) if l.strip()]
    else:
        runs = sorted(f.name[:-len(".16S.fa.gz")] for f in Path(a.src).glob("*.16S.fa.gz"))
    runs = [r for r in runs if (Path(a.src) / f"{r}.16S.fa.gz").exists()]
    if a.limit:
        runs = runs[:a.limit]
    todo = [r for r in runs if not (Path(a.out) / "WGS16S" / f"{r}.s16.tsv").exists()]
    print(f"[w02] {len(runs)} runs, {len(todo)} to do, species ≥{a.species_id}% genus ≥{a.genus_id}%", flush=True)
    st = Path(a.out) / "stats.tsv"
    new = not st.exists()
    t0, done = time.time(), 0
    with open(st, "a") as fs, ProcessPoolExecutor(a.workers) as ex:
        if new:
            fs.write("run\twall_s\tpairs_hit\tpairs_species\tpairs_genus_only\n")
        futs = {ex.submit(one, r, a): r for r in todo}
        for f in as_completed(futs):
            try:
                run, s = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"[w02] {futs[f]} FAILED {e}", flush=True)
                continue
            done += 1
            if s:
                fs.write(f"{run}\t" + "\t".join(map(str, s)) + "\n"); fs.flush()
            if done % 100 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"[w02 {time.strftime('%m-%d %H:%M')}] {done}/{len(todo)}  {el / 60:.0f} min, "
                      f"ETA {el / done * (len(todo) - done) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()

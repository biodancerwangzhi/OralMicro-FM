#!/usr/bin/env python3
"""Merge metagenomic 16S counts into cross-study long tables, same format as the genus/species tables of s02_build_tables.py merge.

Input:
  OUT/WGS16S/{run}.s16.tsv   per-run output of s01_stream_pipeline.py --wgs-stop s16 (level/hmt/genus/name/count)
  run_metadata.tsv           m06 run table, for study and keep

Processing:
  species rows -> one row in the species table, also added to its genus in the genus table
  genus rows (reads resolved only to genus) -> genus table counts; species table gets "{genus} (unresolved)" with empty hmt
  runs with keep=0 or not in run_metadata.tsv are left out and listed in excluded_runs.tsv

Output (OUT/tables_wgs/):
  genus_counts.tsv.gz     run, study, genus, count
  species_counts.tsv.gz   run, study, hmt, species, count
  runs.tsv                run, study, reads_species, reads_genus_only, reads_total
  excluded_runs.tsv       run, reason

Usage:
  python3 scripts/preprocess/wgs/w01_merge_wgs16s.py --out /data/wgs
  python3 scripts/preprocess/wgs/w01_merge_wgs16s.py --out work/demo --all   # no keep filter
"""
import argparse
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s16"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import META as META_STD  # noqa: E402
from s01_stream_pipeline import ROOT  # noqa: E402


def load_run_meta(path):
    """run_metadata.tsv → {run: (study, keep)}"""
    m = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            m[r["run_accession"]] = (r["study_accession"], r.get("keep", "1"))
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="--out of stream_pipeline (contains WGS16S/)")
    p.add_argument("--run-meta", default=str(META_STD / "run_metadata.tsv"))
    p.add_argument("--all", action="store_true", help="also include runs with keep=0")
    a = p.parse_args()

    out = Path(a.out)
    files = sorted((out / "WGS16S").glob("*.s16.tsv"))
    meta = load_run_meta(a.run_meta) if Path(a.run_meta).exists() else {}
    tdir = out / "tables_wgs"
    tdir.mkdir(parents=True, exist_ok=True)

    g_cnt, s_cnt, runs, excluded = defaultdict(int), defaultdict(int), [], []
    for fp in files:
        run = fp.name[:-len(".s16.tsv")]
        if run not in meta:
            excluded.append((run, "not_in_run_metadata"))
            continue
        study, keep = meta[run]
        if keep != "1" and not a.all:
            excluded.append((run, "keep=0"))
            continue
        n_sp = n_gen = 0
        with open(fp) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                n, g = int(r["count"]), r["genus"]
                g_cnt[(run, study, g)] += n
                if r["level"] == "species":
                    s_cnt[(run, study, r["hmt"], r["name"])] += n
                    n_sp += n
                else:
                    s_cnt[(run, study, "", f"{g} (unresolved)")] += n
                    n_gen += n
        runs.append((run, study, n_sp, n_gen, n_sp + n_gen))

    tmp = {k: tdir / f"{k}.tmp" for k in ("genus", "species", "runs", "excluded")}
    with gzip.open(tmp["genus"], "wt") as f:
        f.write("run\tstudy\tgenus\tcount\n")
        for (run, study, g), n in sorted(g_cnt.items()):
            f.write(f"{run}\t{study}\t{g}\t{n}\n")
    with gzip.open(tmp["species"], "wt") as f:
        f.write("run\tstudy\thmt\tspecies\tcount\n")
        for (run, study, h, s), n in sorted(s_cnt.items()):
            f.write(f"{run}\t{study}\t{h}\t{s}\t{n}\n")
    with open(tmp["runs"], "w") as f:
        f.write("run\tstudy\treads_species\treads_genus_only\treads_total\n")
        for r in runs:
            f.write("\t".join(map(str, r)) + "\n")
    with open(tmp["excluded"], "w") as f:
        f.write("run\treason\n")
        for r in excluded:
            f.write("\t".join(r) + "\n")
    names = {"genus": "genus_counts.tsv.gz", "species": "species_counts.tsv.gz",
             "runs": "runs.tsv", "excluded": "excluded_runs.tsv"}
    for k, fp in tmp.items():
        fp.replace(tdir / names[k])
    print(f"merge: {len(files)} run files, included {len(runs)}, excluded {len(excluded)}, "
          f"{len({k[1] for k in g_cnt})} studies -> {tdir}")


if __name__ == "__main__":
    main()

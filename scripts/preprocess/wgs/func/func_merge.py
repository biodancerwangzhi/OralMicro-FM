#!/usr/bin/env python
"""Merge per-run outputs of func_pipeline.py into tables (runs with meta.json status == done only).
With --mpa-only: also take runs with status == mpa_done (MetaPhlAn finished, HUMAnN not run) and write only
runs.tsv and the three MetaPhlAn tables.

Outputs in --out:
  runs.tsv                  one row per run: layout, reads, MetaPhlAn mapped reads, n species, unaligned %, pairing
  mpa_species_relab.tsv.gz  MetaPhlAn species x run, relative abundance (%)
  mpa_species_reads.tsv.gz  MetaPhlAn species x run, estimated reads
  mpa_genus_relab.tsv.gz    MetaPhlAn genus x run, relative abundance (%)
  pathabundance.tsv.gz      HUMAnN community-level pathways x run (with UNMAPPED / UNINTEGRATED)
  ko_rpk.tsv.gz             KO x run, RPK summed over UniRef90 (same rule as humann_regroup_table: a UniRef90
                            in several KOs counts in each; UNMAPPED kept, the rest in UNGROUPED)
"""
import argparse, gzip, json, os, sys
from pathlib import Path
from collections import defaultdict
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paths import FUNC, EXTERNAL  # noqa: E402


def read_mpa(path):
    sp, ge, stat = {}, {}, {}
    for line in open(path):
        if line.startswith("#"):
            if "reads processed" in line:
                stat["mpa_reads"] = int(line[1:].split()[0])
            elif line.startswith("#estimated_reads_mapped_to_known_clades:"):
                stat["mpa_mapped"] = int(line.strip().split(":")[1])
            continue
        f = line.rstrip("\n").split("\t")
        last = f[0].split("|")[-1]
        if last.startswith("s__"):
            sp[f[0]] = (float(f[2]), int(f[4]))
        elif last.startswith("g__"):
            ge[f[0]] = float(f[2])
    return sp, ge, stat


def read_unstrat(path):
    op = gzip.open if path.endswith(".gz") else open
    d = {}
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or "|" in line:
                continue
            k, v = line.rstrip("\n").split("\t")
            d[k] = float(v)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(FUNC / "per_run"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default=str(FUNC / "pairs_16s.tsv"))
    ap.add_argument("--ko-map", default=str(EXTERNAL / "humann_mapping/map_ko_uniref90.txt.gz"))  # copy of HDD external/humann/utility_mapping
    ap.add_argument("--mpa-only", action="store_true", help="MetaPhlAn tables only; include mpa_done runs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    u2ko = defaultdict(list)
    if not args.mpa_only:
        with gzip.open(args.ko_map, "rt") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                for u in f[1:]:
                    u2ko[u].append(f[0])

    rows, sp_ab, sp_rd, ge_ab, pw, ko = [], {}, {}, {}, {}, {}
    for run in sorted(os.listdir(args.src)):
        d = os.path.join(args.src, run)
        mj = os.path.join(d, "meta.json")
        if not os.path.isfile(mj):
            continue
        m = json.load(open(mj))
        if m.get("status") not in (("done", "mpa_done") if args.mpa_only else ("done",)):
            continue
        sp, ge, stat = read_mpa(os.path.join(d, "metaphlan_bugs_list.tsv"))
        sp_ab[run] = {k: v[0] for k, v in sp.items()}
        sp_rd[run] = {k: v[1] for k, v in sp.items()}
        ge_ab[run] = ge
        if args.mpa_only:
            dc = m.get("deacon", {})
            rows.append(dict(run=run, status=m.get("status"), layout=m.get("layout"), reads_raw=dc.get("seqs_in"),
                             host_removed_pct=round(100 * dc.get("seqs_removed_proportion", float("nan")), 3),
                             reads_to_metaphlan=m.get("reads_to_humann"), mpa_mapped=stat.get("mpa_mapped"),
                             n_species=len(sp), finished=m.get("finished")))
            continue
        pw[run] = read_unstrat(os.path.join(d, "pathabundance.tsv"))
        k = defaultdict(float)
        for u, v in read_unstrat(os.path.join(d, "genefamilies.tsv.gz")).items():
            if u == "UNMAPPED":
                k[u] += v
            elif u in u2ko:
                for x in u2ko[u]:
                    k[x] += v
            else:
                k["UNGROUPED"] += v
        ko[run] = k
        dc = m.get("deacon", {})
        rows.append(dict(run=run, layout=m.get("layout"), reads_raw=dc.get("seqs_in"),
                         host_removed_pct=round(100 * dc.get("seqs_removed_proportion", float("nan")), 3),
                         reads_to_humann=m.get("reads_to_humann"), mpa_mapped=stat.get("mpa_mapped"),
                         n_species=len(sp), n_pathways=sum(1 for p in pw[run] if not p.startswith("UN")),
                         n_ko=sum(1 for p in k if p.startswith("K")),
                         unaligned_after_nuc_pct=m.get("unaligned_after_nuc_pct"), finished=m.get("finished")))

    runs = pd.DataFrame(rows)
    pairs = pd.read_csv(args.pairs, sep="\t")
    agg = pairs.groupby("run_wgs").agg(study=("study", "first"), sample=("sample", "first"),
                                       run_16s=("run_16s", ";".join), split_16s=("split_16s", ";".join)).reset_index()
    runs = runs.merge(agg, left_on="run", right_on="run_wgs", how="left").drop(columns="run_wgs")
    runs.to_csv(os.path.join(args.out, "runs.tsv"), sep="\t", index=False)

    for name, d, idx in [("mpa_species_relab", sp_ab, "clade"), ("mpa_species_reads", sp_rd, "clade"),
                         ("mpa_genus_relab", ge_ab, "clade"), ("pathabundance", pw, "pathway"), ("ko_rpk", ko, "ko")]:
        if args.mpa_only and not name.startswith("mpa_"):
            continue
        t = pd.DataFrame(d).fillna(0).sort_index()
        t.index.name = idx
        t.to_csv(os.path.join(args.out, name + ".tsv.gz"), sep="\t", float_format="%.6g")
        print(name, t.shape)
    print("runs", len(runs))


if __name__ == "__main__":
    main()

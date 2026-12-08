"""Genus table from MGnify SSU taxonomy, in the same layout as data/feat. env fm-bench.

Input  MG_TAX  (default BENCH_DIR/data/mgnify/tax_long.tsv from mg_fetch_tax.py; run, pipeline, lineage, count)
       MG_RUNS (default BENCH_DIR/data/tasks/all_runs.txt; "all" = every run in MG_TAX)
Output FEAT (BENCH_DIR/data/feat): runs.txt, genus_counts.npz, genus_names.txt, genus_lineage.tsv, run_pipeline.tsv
Part A main benchmark: BENCH_DIR=~/OralMicro-FM/bench/mgnify python build_mgnify_feat.py
Old MGnify-input control: run_mgnify_ctrl.sh sets MG_TAX=/tmp/mgq/mgnify_tax_long.tsv MG_RUNS=all BENCH_FEAT=...
Per run the newest pipeline version is kept. Reads without a genus become a placeholder named after the
deepest assigned rank (MGM skips placeholders; Waypoint falls back to family/order/class/phylum),
unclassified reads (Root / domain only) become "Unassigned" -- same conventions as build_features.py.
"""
import os, numpy as np, pandas as pd, scipy.sparse as sp

from benchlib import B, BD, FEAT as OUT, TASKS_DIR

os.makedirs(OUT, exist_ok=True)
RANKS = ["d", "p", "c", "o", "f", "g"]
TAX = os.environ.get("MG_TAX", f"{BD}/mgnify/tax_long.tsv")
RUNS = os.environ.get("MG_RUNS", f"{TASKS_DIR}/all_runs.txt")

t = pd.read_csv(TAX, sep="\t", dtype={"lineage": str, "pipeline": str})
if RUNS != "all":
    t = t[t.run.isin(set(open(RUNS).read().split()))]
t["pv"] = t.pipeline.astype(float)
newest = t.groupby("run").pv.max()
t = t[t.pv.values == t.run.map(newest).values]
t = t.drop_duplicates(["run", "pipeline", "lineage"])  # a study interrupted mid-write is fetched again on resume
print("runs", t.run.nunique(), "pipeline of kept table:", newest.value_counts().to_dict())


DOMAINS = {"Bacteria", "Archaea", "Eukaryota"}


def parse(lin):
    # v4/v5: Root?;sk__Bacteria;k__;p__..;s__   v2/v3: Root;k__Bacteria;p__..;s__   (k__ = domain only in v2/v3)
    r = dict.fromkeys(RANKS, "")
    for part in str(lin).split(";"):
        k, _, v = part.partition("__")
        if not v:
            continue
        if k == "sk" or (k == "k" and v in DOMAINS):
            r["d"] = v
        elif k in RANKS[1:]:
            r[k] = v
    return r


def genus_name(r):
    if r["g"]:
        return r["g"]
    deep = next((f"{k}__{r[k]}" for k in ("f", "o", "c", "p") if r[k]), None)
    return f"Unclassified {deep}" if deep else "Unassigned"


lins = pd.DataFrame([parse(l) for l in t.lineage.unique()], index=t.lineage.unique())
lins["genus"] = lins.apply(genus_name, axis=1)
t["genus"] = t.lineage.map(lins.genus)

runs = sorted(t.run.unique()); ridx = {r: i for i, r in enumerate(runs)}
g = t.groupby(["run", "genus"], as_index=False)["count"].sum()
names = sorted(g.genus.unique()); fidx = {f: i for i, f in enumerate(names)}
m = sp.csr_matrix((g["count"].values, (g.run.map(ridx).values, g.genus.map(fidx).values)),
                  shape=(len(runs), len(names)))
sp.save_npz(f"{OUT}/genus_counts.npz", m)
open(f"{OUT}/genus_names.txt", "w").write("\n".join(names) + "\n")
open(f"{OUT}/runs.txt", "w").write("\n".join(runs) + "\n")
newest.loc[runs].rename("pipeline").to_csv(f"{OUT}/run_pipeline.tsv", sep="\t")

# lineage per genus name: majority (by reads) over source lineages
w = t.groupby("lineage")["count"].sum()
L = lins.assign(n=w.reindex(lins.index).fillna(0)).sort_values("n", ascending=False).drop_duplicates("genus")
gl = pd.DataFrame({"genus": names}).merge(L[["genus"] + RANKS[:5]], on="genus", how="left").fillna("")
gl["placeholder"] = gl.genus.str.contains(r"\[|\s", regex=True)
gl.to_csv(f"{OUT}/genus_lineage.tsv", sep="\t", index=False)

tot = np.asarray(m.sum(0)).ravel()
print("genus table", m.shape, "nnz", m.nnz, "empty runs", int((m.sum(1) == 0).sum()))
print("read frac: Unassigned", tot[[i for i, n in enumerate(names) if n == "Unassigned"]].sum() / tot.sum(),
      "placeholder", tot[gl.placeholder.values].sum() / tot.sum())
print("median reads/run", float(np.median(np.asarray(m.sum(1)).ravel())))

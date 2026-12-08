"""MGM2 inputs: abundance table relabelled with a no-kingdom lineage p__..;g__..(;s__..) (see dev/mgm2_label_test.py).
Step 1 (env fm-bench): write data/mgm2/{variant}.csv  (rows=labels, cols=runs).
  our tables: species table + ORALFM_HOME/fm_smoke/labels/labels.tsv (HOMD lineage)
  MGnify:     no species table -> genus table, label built from genus_lineage.tsv (MGnify already uses old names)
Build + extract are done by run_embed_all.sh / run_mgnify_bench.sh; step 2 (`collect`) reorders the h5 outputs into emb/*.npy.
"""
import sys, os, numpy as np, pandas as pd
from benchlib import load_runs, load_names, load_counts, save_emb, FEAT, RES, B, BD, H


def genus_labels():
    gl = pd.read_csv(f"{FEAT}/genus_lineage.tsv", sep="\t", keep_default_na=False, dtype=str)
    def lab(r):
        if r.genus == "Unassigned":
            return "Unassigned"
        parts = [f"{k}__{getattr(r, k)}" for k in ("p", "c", "o", "f") if getattr(r, k)]
        if r.placeholder != "True":
            parts.append("g__" + r.genus)
        return ";".join(parts) or "Unassigned"
    return gl.apply(lab, axis=1).values

D = f"{BD}/mgm2"; os.makedirs(D, exist_ok=True)
runs = load_runs()
if sys.argv[1] == "csv":
    kind = "species" if os.path.exists(f"{FEAT}/species_lineage.tsv") else "genus"
    if kind == "species":
        lab = pd.read_csv(f"{H}/fm_smoke/labels/labels.tsv", sep="\t", keep_default_na=False, dtype=str)
        sl = pd.read_csv(f"{FEAT}/species_lineage.tsv", sep="\t", keep_default_na=False, dtype=str)
        m = sl.merge(lab, on=["hmt", "species"], how="left")
        print("species without label:", m.noking.isna().sum(), m[m.noking.isna()].species.tolist()[:10])
        row_lab = m.noking.fillna("Unassigned").values
    else:
        row_lab = genus_labels()
    labels = sorted(set(row_lab)); li = {l: i for i, l in enumerate(labels)}
    G = np.zeros((len(row_lab), len(labels))); G[np.arange(len(row_lab)), [li[l] for l in row_lab]] = 1
    print(kind, "rows", len(row_lab), "labels", len(labels), flush=True)
    for variant in sys.argv[2:]:
        X = load_counts(kind, variant) @ G
        pd.DataFrame(X.T, index=labels, columns=runs).to_csv(f"{D}/{variant}.csv", float_format="%.6g")
        print(variant, X.shape, flush=True)
elif sys.argv[1] == "collect":
    import h5py
    for f in sorted(os.listdir(D)):
        if not f.endswith(".h5") or f.endswith("_resolved.h5"):
            continue
        h = h5py.File(f"{D}/{f}")
        ids = [x.decode() if isinstance(x, bytes) else x for x in h["sample_ids"][:]]
        E = h["embeddings"][:]
        pos = {r: i for i, r in enumerate(ids)}
        out = np.zeros((len(runs), E.shape[1]), np.float32)
        miss = [r for r in runs if r not in pos]
        out[[i for i, r in enumerate(runs) if r in pos]] = E[[pos[r] for r in runs if r in pos]]
        print(f, E.shape, "missing", len(miss))
        save_emb("mgm2" + f[:-3], out)

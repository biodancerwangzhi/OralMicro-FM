"""Goal-loop pass/fail (locked 2026-11-05 22:30, see goal_lock.md; not to be loosened).
usage: python goal_judge.py TAG        (TAG = embedding tag fm_TAG, written by goal_eval.sh)
The model must keep the input information AND add something on top, pure FM mean embedding only (no clr concat):
  G1 bench grp, 9 tasks, official probe (C grid, 5 folds): mean >= clr-species-base + 0.010   (0.6673 -> 0.6773)
  G2 bench grp1..grp4: every one of the 4 split means > clr-species-base on that split
  G3 MGnify perio+site, grp + grp1..4 (10 values): mean >= clr-genus-base + 0.010             (0.6784 -> 0.6884)
  G4 information kept: out-of-fold ridge R2 of the species clr columns from the embedding >= 0.725
     (clean_rsd_full@ep5 0.675, input view 0.94; same recipe as oralfm_work/leak_diag.py part 2)
Prints one line starting with PASS / FAIL / MISSING; exit 0 = PASS, 1 = FAIL, 2 = MISSING."""
import json, os, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Corpus  # noqa: E402
from c02_pretrain import ROOT  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

H = ROOT / "bench"
TASKS = "age caries covid hiv ibd oscc perio sex site".split()
SPLITS = ["grp", "grp1", "grp2", "grp3", "grp4"]


def mm(d):  # as judge2.mm (judge2.py runs on import, so not imported)
    for k in ("auroc", "bal_acc", "spearman"):
        if k in d: return d[k]


def get(bench, feat, t, s):
    p = bench / "results/probe" / f"{feat}__lr__{t}__{s}.json"
    return mm(json.load(open(p))) if p.exists() else np.nan


def r2_species(E, n=12000, seed=0):
    """Weighted R2 of species (non-unresolved) clr columns, best ridge alpha; clr as c03_embed.build_clr."""
    args = json.load(open(ROOT / "runs_clean_ofat/clean_rsd_full/args.json"))
    corpus = args["corpus"] if os.path.isdir(args["corpus"]) else str(ROOT / "data/preprocess/corpus" / Path(args["corpus"]).name)
    C = Corpus(corpus)
    feat = bench_data(H) / "feat"
    runs = [l.strip() for l in open(feat / "runs.txt") if l.strip()]
    rows = np.array([C.row_of.get(r, -1) for r in runs]); have = np.where(rows >= 0)[0]
    names = [l.rstrip("\n") for l in open(feat / "species_names.txt") if l.strip()]
    z = np.load(feat / "species_counts.npz")
    X = np.zeros(tuple(z["shape"]), np.float64)
    X[np.repeat(np.arange(X.shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
    unres = np.array(["(unresolved)" in s for s in names])
    cid = dict(zip(C.vocab.name, C.vocab.id)); col_tok = np.array([cid.get(s, -1) for s in names])
    present = np.bincount(C.tok[C.cnt > 0], minlength=C.V).astype(np.float64) / len(C.runs)
    pres = np.where(col_tok >= 0, present[np.maximum(col_tok, 0)], (X > 0).mean(0))
    keep = pres >= 0.001
    L = np.log(X + 0.5); CLR = (L - L.mean(1, keepdims=True))[:, keep]
    sub = np.random.default_rng(seed).choice(have, min(n, len(have)), replace=False)
    Y, F, sp = CLR[sub], E[sub], ~unres[keep]
    best = -np.inf
    for al in (1, 10, 100, 1000):
        P = np.zeros_like(Y)
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(F):
            sc = StandardScaler().fit(F[tr])
            P[te] = Ridge(alpha=al).fit(sc.transform(F[tr]), Y[tr]).predict(sc.transform(F[te]))
        res = ((Y - P) ** 2).sum(0); tot = ((Y - Y.mean(0)) ** 2).sum(0)
        best = max(best, float((tot[sp] - res[sp]).sum() / tot[sp].sum()))
    return best


def main():
    tag = sys.argv[1]
    feat = f"emb-fm_{tag}_mean"
    a = {s: np.array([get(H, feat, t, s) for t in TASKS]) for s in SPLITS}
    c = {s: np.array([get(H, "clr-species-base", t, s) for t in TASKS]) for s in SPLITS}
    ma = np.array([get(H / "mgnify", feat, t, s) for t in ("perio", "site") for s in SPLITS])
    mc = np.array([get(H / "mgnify", "clr-genus-base", t, s) for t in ("perio", "site") for s in SPLITS])
    miss = int(sum(np.isnan(v).sum() for v in a.values())) + int(np.isnan(ma).sum())
    if miss:
        print(f"MISSING {tag}: {miss} probe results absent"); sys.exit(2)
    E = np.load(H / "emb" / f"fm_{tag}_mean.npy")
    r2 = r2_species(E)
    g = {s: (float(a[s].mean()), float(c[s].mean())) for s in SPLITS}
    G1 = g["grp"][0] >= g["grp"][1] + 0.010
    G2 = all(g[s][0] > g[s][1] for s in SPLITS[1:])
    G3 = ma.mean() >= mc.mean() + 0.010
    G4 = r2 >= 0.725
    G1, G2, G3, G4 = bool(G1), bool(G2), bool(G3), bool(G4)
    ok = G1 and G2 and G3 and G4
    rep = {"tag": tag, "pass": ok, "G1": G1, "G2": G2, "G3": G3, "G4": G4, "split_means": g,
           "grp_tasks": dict(zip(TASKS, a["grp"].round(4).tolist())),
           "mgnify": [float(ma.mean()), float(mc.mean())], "r2_species": r2}
    out = ROOT / "runs_goal" / "judge"; out.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out / f"{tag}.json", "w"), indent=1)
    d = [g[s][0] - g[s][1] for s in SPLITS[1:]]
    print(f"{'PASS' if ok else 'FAIL'} {tag}: grp {g['grp'][0]:.4f} vs clr {g['grp'][1]:.4f} "
          f"({g['grp'][0] - g['grp'][1]:+.4f}{' ok' if G1 else ''}) | grp1-4 min {min(d):+.4f}{' ok' if G2 else ''} "
          f"| mgnify {ma.mean():.4f} vs clr {mc.mean():.4f} ({ma.mean() - mc.mean():+.4f}{' ok' if G3 else ''}) "
          f"| R2 {r2:.3f}{' ok' if G4 else ''}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

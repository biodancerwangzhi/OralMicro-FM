"""R: does the frozen representation still carry sequencing-region (16S hypervariable region) information?
Four tests, from leaky to honest.

 A  random 5-fold region probe (reproduces the old tech_probe number; region ~ study => inflated)
 B  study-grouped 5-fold region probe (no study identity leak; honest "independent region signal")
 C  within-study region probe (only multi-region studies; region varies inside a study => truly honest)
 D  distance compression: within study+site, cosine distance of same-region vs cross-region pairs

Reference features: FM (comb_rsd mean/cls), clr-species, clr-genus, randinit mean. Chance for k classes ~ 1/k.

usage: python region_probe.py   -> results/region/region_probe.json
"""
import os, sys, json, itertools, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchlib import RES, H
from probe import features, load_task

warnings.filterwarnings("ignore")
OUT = f"{RES}/region"; os.makedirs(OUT, exist_ok=True)
SEED = 0
MIN_CLS = 200
MAIN = ["V1-V2", "V1-V3", "V3-V4", "V4", "V4-V5", "V3"]

FEATS = {
    "fm_comb_rsd_mean": "emb:fm_comb_rsd_mean",
    "fm_comb_rsd_cls": "emb:fm_comb_rsd_cls",
    "fm_randinit_mean": "emb:fm_randinit_rsd_mean",
    "clr_species": "clr:species:base",
    "clr_genus": "clr:genus:base",
    # counterfactual: region token permuted across runs / all tech tokens removed
    "fm_comb_rsd_shufREG": "emb:fm_comb_rsd_shufREG_mean",
    "fm_comb_rsd_s1_shufREG": "emb:fm_comb_rsd_s1_shufREG_mean",
    "fm_randinit_shufREG": "emb:fm_randinit_rsd_shufREG_mean",
    "fm_comb_rsd_noTECH": "emb:fm_comb_rsd_noTECH_mean",
}


def load_pool(task="site"):
    d = load_task(task)
    reg = pd.read_csv(f"{H}/data/preprocess/metadata/region_inferred.tsv", sep="\t", dtype=str)
    reg = reg[reg.status == "ok"]
    d = d.merge(reg[["run_accession", "region"]].rename(columns={"run_accession": "run"}), on="run", how="left")
    return d


def cv_score(X, y, groups=None, sub=None, seed=SEED):
    """5-fold stratified (or study-grouped) LR, fixed C=0.1 as in tech_probe. Returns bal_acc, macro_f1, n."""
    idx = np.arange(len(y))
    if sub and len(idx) > sub:
        idx = np.random.default_rng(seed).choice(idx, sub, replace=False)
    XX, yy = X[idx], y[idx]
    pred = np.zeros(len(idx), int)
    if groups is None:
        splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(XX, yy)
    else:
        splits = GroupKFold(5).split(XX, yy, groups[idx])
    ok = True
    for tr, te in splits:
        if len(np.unique(yy[tr])) < 2:
            ok = False; break
        sc = StandardScaler().fit(XX[tr])
        m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(XX[tr]), yy[tr])
        pred[te] = m.predict(sc.transform(XX[te]))
    if not ok:
        return None
    return dict(bal_acc=float(balanced_accuracy_score(yy, pred)), macro_f1=float(f1_score(yy, pred, average="macro")), n=int(len(idx)))


def test_A_B(d, feat):
    """A: random 5-fold. B: study-grouped. Regions with >=MIN_CLS samples."""
    keep = d.region.isin(d.region.value_counts()[lambda s: s >= MIN_CLS].index)
    e = d[keep]
    y = pd.factorize(e.region)[0]
    X = features(feat)[e.row.values]
    A = cv_score(X, y, sub=4000)
    B = cv_score(X, y, groups=e.study.values, sub=4000)
    return dict(A_random=A, B_study_grouped=B, ncls=int(y.max() + 1),
                base_rate=float(pd.Series(y).value_counts(normalize=True).max()),
                cls_names=[str(c) for c in pd.factorize(e.region)[1]])


def test_C(d, feat, min_n=10):
    """Within-study region probe: for each multi-region study, 5-fold stratified CV on its own samples."""
    d = d.dropna(subset=["region"])
    g = d.groupby("study").region.nunique()
    multi = d[d.study.isin(g[g >= 2].index)]
    per = []
    for st, gg in multi.groupby("study"):
        if len(gg) < min_n or gg.region.nunique() < 2:
            continue
        y = pd.factorize(gg.region)[0]
        cnt = np.bincount(y)
        if cnt.min() < 3:  # need >=3 per class for stratified 5-fold
            continue
        X = features(feat)[gg.row.values]
        r = cv_score(X, y, sub=None)
        if r:
            r.update(study=st, ncls=int(y.max() + 1), regions=sorted(gg.region.unique().tolist()))
            per.append(r)
    if not per:
        return None
    # weight by n, and also report a pooled number = mean of per-study bal_acc (chance = 1/ncls)
    w = np.array([p["n"] for p in per], float)
    bal = np.array([p["bal_acc"] for p in per], float)
    chance = np.array([1.0 / p["ncls"] for p in per], float)
    return dict(n_studies=len(per), n_samples=int(w.sum()),
                weighted_bal_acc=float((bal * w).sum() / w.sum()),
                mean_bal_acc=float(bal.mean()), mean_chance=float(chance.mean()),
                excess_over_chance=float((bal - chance).mean()),
                n_studies_above_chance=int((bal > chance + 0.10).sum()),
                per_study=per)


def test_D(d, feat, min_pairs=20):
    """Within study+site: cosine distance same-region vs cross-region pairs. ratio = cross/same (>1 => region separates)."""
    d = d.dropna(subset=["region"])
    X = features(feat)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    same, cross, per = [], [], []
    for (st, si), gg in d.groupby(["study", "y"]):
        if gg.region.nunique() < 2 or len(gg) > 400:
            gg = gg.sample(min(len(gg), 400), random_state=SEED)
        rows = gg.row.values; rr = gg.region.values
        if len(rows) < 2:
            continue
        S = 1 - Xn[rows] @ Xn[rows].T
        iu = np.triu_indices(len(rows), 1)
        sd = S[iu]; same_mask = rr[iu[0]] == rr[iu[1]]
        ns, nc = int(same_mask.sum()), int((~same_mask).sum())
        if ns < 5 or nc < 5:
            continue
        ms, mc = float(sd[same_mask].mean()), float(sd[~same_mask].mean())
        same.append(ms); cross.append(mc)
        per.append(dict(study=st, site=str(si), n=len(rows), n_same=ns, n_cross=nc, same=ms, cross=mc, ratio=mc / max(ms, 1e-9)))
    if not per:
        return None
    return dict(n_study_site=len(per), same=float(np.mean(same)), cross=float(np.mean(cross)),
                ratio=float(np.mean(cross) / max(np.mean(same), 1e-9)), per=per)


if __name__ == "__main__":
    out = f"{OUT}/region_probe.json"
    res = {}
    if os.path.exists(out):
        res = json.load(open(out))
    d = load_pool()
    print("pool", len(d), "region na", int(d.region.isna().sum()), "region counts",
          d.region.value_counts().head(8).to_dict(), flush=True)
    for name, feat in FEATS.items():
        if name in res:
            print(name, "skip", flush=True); continue
        r = {"A_B": test_A_B(d, feat), "C": test_C(d, feat), "D": test_D(d, feat)}
        res[name] = r
        a, b = r["A_B"]["A_random"], r["A_B"]["B_study_grouped"]
        c, dd = r["C"], r["D"]
        print(f"{name}: A={a and round(a['bal_acc'],3)} B={b and round(b['bal_acc'],3)} "
              f"C={c and (round(c['weighted_bal_acc'],3), round(c['mean_chance'],3), c['n_studies'])} "
              f"D={dd and (round(dd['same'],4), round(dd['cross'],4), round(dd['ratio'],2))}", flush=True)
        json.dump(res, open(out, "w"), default=float, indent=1)
    print("wrote", out)

"""A4-5: how much technical / batch information each representation carries.
Pool = site-task samples (non-disease, 5 body sites). Random 5-fold, LR (C tuned like probe.py).
Targets: study (30 largest studies), platform (ILLUMINA/ION_TORRENT/LS454), region (inferred 16S region,
classes with >=200 samples), MGnify pipeline version (MGnify benchmark only), and body site within
the same sub-pool for reference.
usage: tech_probe.py feat1,feat2,...   -> results/tech/<feat>.json
"""
import sys, os, json, numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
from benchlib import RES, H
from probe import features, load_task

warnings.filterwarnings("ignore")
OUT = f"{RES}/tech"; os.makedirs(OUT, exist_ok=True)
d = load_task("site")
reg = pd.read_csv(f"{H}/data/preprocess/metadata/region_inferred.tsv", sep="\t", dtype=str)
reg = reg[reg.status.fillna("") == "ok"] if "ok" in set(reg.status) else reg
d = d.merge(reg[["run_accession", "region"]].rename(columns={"run_accession": "run"}), on="run", how="left")
top = d.study.value_counts().index[:30]


def targets():
    t = {"study": d.study.where(d.study.isin(top)), "platform": d.instrument_platform,
         "site": d.y}
    r = d.region.where(d.region.isin(d.region.value_counts()[lambda s: s >= 200].index))
    t["region"] = r
    if "pipeline" in d:
        t["pipeline"] = d.pipeline.astype(str).where(d.pipeline.astype(str).map(d.pipeline.astype(str).value_counts()) >= 50)
    return t


def evaluate(X, y, sub=4000, seed=0):
    m = y.notna().values
    idx = np.where(m)[0]
    rng = np.random.default_rng(seed)
    if len(idx) > sub:
        idx = rng.choice(idx, sub, replace=False)
    yy = pd.factorize(y.values[idx])[0]; XX = X[idx]
    pred = np.zeros(len(idx), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(XX, yy):
        sc = StandardScaler().fit(XX[tr])
        pred[te] = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(XX[tr]), yy[tr]).predict(sc.transform(XX[te]))
    return dict(n=len(idx), ncls=int(yy.max() + 1), macro_f1=f1_score(yy, pred, average="macro"),
                bal_acc=balanced_accuracy_score(yy, pred))


def run(feat):
    out = f"{OUT}/{feat.replace(':', '-')}.json"
    if os.path.exists(out):
        return feat, "skip"
    X = features(feat)[d.row.values]
    r = {k: evaluate(X, y) for k, y in targets().items()}
    json.dump(r, open(out, "w"), default=float)
    return feat, {k: round(v["bal_acc"], 3) for k, v in r.items()}


if __name__ == "__main__":
    print({k: int(v.notna().sum()) for k, v in targets().items()}, "regions:", d.region.value_counts().head(8).to_dict())
    for f, r in Parallel(n_jobs=8)(delayed(run)(f) for f in sys.argv[1].split(",")):
        print(f, r, flush=True)

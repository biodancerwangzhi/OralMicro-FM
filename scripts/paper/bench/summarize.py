"""Collect all results into markdown tables (results/summary.md). env fm-bench.
Finetune OOF predictions are scored here with the same metric code as probe.py.
Fold-seed spread: probe scores over grp, grp1..grp4 (5 study-grouped partitions) -> results/seeds.tsv.
Bootstrap CI: resample split groups (studies, merged when they share data; cluster bootstrap, 300x) on grp-split OOF predictions."""
import json, os, sys, glob, numpy as np, pandas as pd
from probe import metrics, load_task, OUT as PROBE
from benchlib import RES, kind_of, fold_col
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error, balanced_accuracy_score

MAIN = {"bin": "auroc", "mc": "bal_acc", "reg": "mae"}   # site -> balanced accuracy, as in judge2


def cluster_ci(task, P, n=1000, seed=0):
    d = load_task(task); k = kind_of(task)
    y = d.y.astype(float).values if k == "reg" else pd.factorize(d.y, sort=True)[0]
    st = d.split_group.values; us = np.unique(st); rng = np.random.default_rng(seed)
    idx_by = {s: np.where(st == s)[0] for s in us}; vals = []
    for _ in range(n):
        ii = np.concatenate([idx_by[s] for s in rng.choice(us, len(us))])
        try:
            if k == "bin": vals.append(roc_auc_score(y[ii], P[ii, 1]))
            elif k == "mc": vals.append(balanced_accuracy_score(y[ii], P[ii].argmax(1)))
            else: vals.append(mean_absolute_error(y[ii], P[ii]))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


def probe_table():
    rows = []
    for f in glob.glob(f"{PROBE}/*.json"):
        r = json.load(open(f))
        if r.get("frac"): continue
        k = kind_of(r["task"])
        rows.append(dict(feat=r["feat"], learner=r["learner"], task=r["task"], split=r["split"],
                         score=r[MAIN[k]], within=r.get("auroc_within_study_mean"), file=f))
    return pd.DataFrame(rows)


def ft_table():
    rows = []
    for f in glob.glob(f"{RES}/ft/*.json"):
        r = json.load(open(f)); t = r["task"]; k = kind_of(t)
        d = load_task(t); P = np.load(f.replace(".json", ".oof.npy"))
        y = d.y.astype(float).values if k == "reg" else pd.factorize(d.y, sort=True)[0]
        folds = d[fold_col(r["split"])].values
        m = metrics(k, y, P, folds, d.study.values)
        rows.append(dict(feat="ft:" + r["model"], learner="ft", task=t, split=r["split"], score=m[MAIN[k]],
                         within=m.get("auroc_within_study_mean"), minutes=r["minutes"],
                         file=f.replace(".json", ".oof.npy")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = probe_table(); f = ft_table() if glob.glob(f"{RES}/ft/*.json") else pd.DataFrame()
    a = pd.concat([p, f], ignore_index=True)
    a.to_csv(f"{RES}/all_scores.tsv", sep="\t", index=False)
    out = ["# Summary (auto-generated)\n"]
    for split in ["grp", "rand", "loso"]:
        s = a[a.split == split]
        if s.empty: continue
        w = s.pivot_table(index=["feat", "learner"], columns="task", values="score", aggfunc="first")
        out.append(f"\n## split={split}  (AUROC for disease/sex, balanced accuracy for site, MAE for age)\n")
        out.append(w.round(3).to_markdown())
    g = a[a.split.str.fullmatch(r"grp\d?") & (a.learner != "ft")]
    if g.split.nunique() > 1:
        sd = g.groupby(["feat", "learner", "task"]).score.agg(["mean", "std", "count"]).reset_index()
        sd.to_csv(f"{RES}/seeds.tsv", sep="\t", index=False)
        sd["cell"] = sd["mean"].map("{:.3f}".format) + " ± " + sd["std"].map("{:.3f}".format)
        out.append(f"\n## split=grp over {g.split.nunique()} fold seeds, mean ± sd\n")
        out.append(sd.pivot_table(index=["feat", "learner"], columns="task", values="cell", aggfunc="first").to_markdown())
    w = a[(a.split == "grp") & a.within.notna()].pivot_table(index=["feat", "learner"], columns="task",
                                                             values="within", aggfunc="first")
    out.append("\n## split=grp, mean within-study AUROC\n"); out.append(w.round(3).to_markdown())
    tech = []
    for fp in glob.glob(f"{RES}/tech/*.json"):
        r = json.load(open(fp)); tech.append({"feat": os.path.basename(fp)[:-5], **{k: v["bal_acc"] for k, v in r.items()}})
    if tech:
        out.append("\n## A4-5 technical probe (balanced accuracy, random 5-fold, n<=4000)\n")
        out.append(pd.DataFrame(tech).set_index("feat").round(3).to_markdown())
    open(f"{RES}/summary.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    # cluster-bootstrap CI over studies, grp split (slow; only with --ci)
    if "--ci" not in sys.argv: sys.exit()
    ci = []
    g = a[a.split == "grp"]
    for t in g.task.unique():
        for _, r in g[g.task == t].iterrows():
            P = np.load(r.file.replace(".json", ".oof.npy") if r.file.endswith(".json") else r.file)
            lo, hi = cluster_ci(t, P, n=300)
            ci.append(dict(task=t, feat=r.feat, learner=r.learner, score=r.score, lo=lo, hi=hi))
    pd.DataFrame(ci).to_csv(f"{RES}/ci_grp.tsv", sep="\t", index=False)

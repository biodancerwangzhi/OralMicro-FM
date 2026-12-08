"""Derived tables for the A5 write-up, from results/all_scores.tsv + learning-curve jsons.
Writes results/report_tables.md."""
import glob, json, numpy as np, pandas as pd
from benchlib import RES, task_list

a = pd.read_csv(f"{RES}/all_scores.tsv", sep="\t")
a["name"] = a.feat + "|" + a.learner
TASKS = task_list()


def family(f):
    if f.startswith("ft:"): return "FT " + f[3:]
    if f.startswith("emb:mgm2"): return "MGM2-" + f.split("_")[1]
    if f.startswith("emb:mgm"): return "MGM"
    if f.startswith("emb:wp"): return "Waypoint-" + f[6:].split("_")[0]
    return "baseline " + f.split(":")[1]


def variant(f):
    p = f.split(":")[-1].split("_")
    return next((v for v in ("base", "r1k", "pres", "syn") if v in p), "base")


a["family"] = a.feat.map(family); a["variant"] = a.feat.map(variant)
out = []
sign = lambda t: -1 if t == "age" else 1   # age is MAE (lower better)

# 1. best (base-variant, frozen + lr, or baseline any learner) per family, grp
g = a[(a.split == "grp") & (a.variant == "base")].copy()
g["s"] = g.score * g.task.map(sign)
best = g.loc[g.groupby(["family", "task"]).s.idxmax()]
tab = best.pivot(index="family", columns="task", values="score").reindex(columns=TASKS)
rk = g.groupby(["family", "task"]).s.max().unstack().rank(ascending=False).mean(axis=1).round(1)
tab["mean_rank"] = rk
out += ["## T1 best variant per family, split=grp (AUROC / site balanced accuracy / age MAE)\n",
        tab.sort_values("mean_rank").round(3).to_markdown(), ""]
which = best.pivot(index="family", columns="task", values="feat").reindex(columns=TASKS)
out += ["best feature per cell:\n", which.to_markdown(), ""]

# 2. rand - grp gap: per family x task, best base frozen-lr score on each split
d = a[(a.variant == "base") & (a.learner.isin(["lr", "ft"]))]
bb = d.assign(s=d.score * d.task.map(sign)).groupby(["family", "task", "split"]).s.max().unstack()
bb = bb.dropna(subset=["grp", "rand"]).reset_index()
bb["gap"] = (bb.rand - bb.grp)
gg = bb[bb.task != "age"].pivot(index="family", columns="task", values="gap")
gg["mean"] = gg.mean(axis=1)
out += ["## T2 random-split optimism: best rand minus best grp (base, lr/ft), per task\n", gg.round(3).to_markdown(), ""]
if "loso" in d.split.unique():
    lo = d[d.split == "loso"].groupby(["family", "task"]).score.max().unstack()
    out += ["leave-one-study-out (best base, lr):\n", lo.round(3).to_markdown(), ""]

# 3. variant effects (frozen lr, grp): delta vs base of same model/pooling
e = a[(a.split == "grp") & a.feat.str.startswith(("emb:", "clr:"))].copy()
e["key"] = e.feat.str.replace(r"_(base|r1k|pres|syn)", "_V", regex=True).str.replace(r":(base|r1k|pres)$", ":V", regex=True)
pv = e.pivot_table(index=["key", "task"], columns="variant", values="score", aggfunc="first")
rows = []
for v in ("r1k", "pres", "syn"):
    if v not in pv: continue
    dd = (pv[v] - pv["base"]).dropna().reset_index()
    dd["fam"] = dd.key.map(lambda k: family(k.replace("_V", "_base").replace(":V", ":base")))
    dd["delta"] = dd[0] * dd.task.map(sign)
    for (fam, t), x in dd.groupby(["fam", "task"]):
        rows.append(dict(variant=v, family=fam, task=t, delta=x.delta.mean()))
if rows:
    ve = pd.DataFrame(rows).pivot_table(index=["variant", "family"], columns="task", values="delta").reindex(columns=TASKS)
    ve["mean_no_age"] = ve.drop(columns="age", errors="ignore").mean(axis=1)
    out += ["## T3 variant minus base (positive = better; age sign flipped), split=grp\n", ve.round(3).to_markdown(), ""]

# 4. learning curves
lc = []
for f in glob.glob(f"{RES}/probe/*__f*s*.json"):
    r = json.load(open(f))
    lc.append(dict(feat=r["feat"], task=r["task"], frac=r["frac"], seed=r.get("seed"),
                   score=r.get("auroc", r.get("bal_acc", r.get("macro_f1")))))
if lc:
    lc = pd.DataFrame(lc)
    full = a[(a.split == "grp") & (a.learner == "lr") & a.task.isin(lc.task.unique())][["feat", "task", "score"]]
    full["frac"] = 1.0
    L = pd.concat([lc.groupby(["feat", "task", "frac"]).score.mean().reset_index(), full])
    L = L[L.feat.isin(lc.feat.unique())]
    out += ["## T4 learning curves, split=grp (mean over seeds; frac of training folds)\n",
            L.pivot_table(index=["task", "feat"], columns="frac", values="score").round(3).to_markdown(), ""]

# 5. finetune vs frozen probe of same model
ft = a[a.learner == "ft"]
if len(ft):
    m = {"ft:mgm": "emb:mgm_base_last", "ft:wp6m": "emb:wp6m_base_last", "ft:wp45m": "emb:wp45m_base_last",
         "ft:wp170m": "emb:wp170m_base_last", "ft:mgm2small": "emb:mgm2_small_base_cls",
         "ft:mgm2medium": "emb:mgm2_medium_base_cls", "ft:mgm2large": "emb:mgm2_large_base_cls",
         "ft:mgm2xlarge": "emb:mgm2_xlarge_base_cls"}
    rows = []
    for _, r in ft.iterrows():
        q = a[(a.feat == m.get(r.feat)) & (a.task == r.task) & (a.split == r.split) & (a.learner == "lr")]
        rows.append(dict(model=r.feat, task=r.task, split=r.split, ft=r.score,
                         frozen=q.score.iloc[0] if len(q) else np.nan, minutes=r.get("minutes")))
    F = pd.DataFrame(rows); F["delta"] = (F.ft - F.frozen) * F.task.map(sign)
    out += ["## T5 full finetune vs frozen LR probe (same pooling)\n",
            F.sort_values(["split", "model", "task"]).round(3).to_markdown(index=False), ""]

open(f"{RES}/report_tables.md", "w").write("\n".join(out))
print("\n".join(out))

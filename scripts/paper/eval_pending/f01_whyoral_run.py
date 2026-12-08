"""图 1（为什么需要口腔专用模型）a、b、d 三格的汇总脚本：只读已有的探针结果，不训练、不评测。

  python f01_whyoral_run.py list       # 列出要读的结果文件，标出缺的
  python f01_whyoral_run.py collect    # 汇总成 OUT/eval_pending_results.json（画图脚本只读它）

读的是 bench/results/probe/<特征>__<学习器>__<任务>__<划分>.json 和 data/preprocess/bench/tasks/ 下的任务表。
旧的 runs/ 目录不读。c、e、f 三格和 Susagi 一行还没有数，不在这里。
"""
import hashlib, json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G = json.load(open(HERE / "f01_whyoral_grid.json"))
PROBE, TASKS_DIR, OUT = ROOT / G["probe_dir"], ROOT / G["tasks_dir"], ROOT / G["out"]
TASKS = [t["task"] for t in G["tasks"]]
METRIC = {t["task"]: t["metric"] for t in G["tasks"]}


def path(feat, learner, task, split):
    return PROBE / f"{feat}__{learner}__{task}__{split}.json"


def score(feat, learner, task, split):
    """一个结果文件里这个任务的分数；文件不存在返回 None。"""
    p = path(feat, learner, task, split)
    if not p.exists():
        return None
    r = json.load(open(p))
    assert (r["learner"], r["task"], r["split"]) == (learner, task, split) and r["frac"] is None, p
    return float(r[METRIC[task]])


def wanted():
    b, d = G["b"], G["d"]
    for row in b["rows"]:
        for f in filter(None, (row["feat"], row.get("feat_alt"))):
            for t in TASKS:
                yield f, b["learner"], t, b["split"], True
    for ln in d["learners"]:
        for f in (d["species"], d["genus"]):
            for t in TASKS:
                yield f, ln["key"], t, d["split"], True


def bench():
    """a 格示意图里的数：任务表里的 run 数、研究数。"""
    s = pd.read_csv(TASKS_DIR / "summary.tsv", sep="\t")
    inc = s[s.included.astype(str) == "True"]
    assert sorted(inc.task) == sorted(TASKS), f"tasks in the grid differ from the inclusion rule: {inc.task.tolist()}"
    runs, studies, per = set(), set(), []
    for t in TASKS:
        d = pd.read_csv(TASKS_DIR / f"{t}.tsv", sep="\t", usecols=["run", "study", "fold_grp"])
        assert d.fold_grp.nunique() == G["folds"], t
        assert d.groupby("study").fold_grp.nunique().max() == 1, f"{t}: a study is split across folds"
        runs |= set(d.run); studies |= set(d.study)
        per.append(dict(task=t, n_runs=int(len(d)), n_studies=int(d.study.nunique())))
    return dict(n_runs=len(runs), n_studies=len(studies), n_tasks=len(TASKS), folds=G["folds"], tasks=per)


def panel_b():
    b = G["b"]
    rows = []
    for row in b["rows"]:
        r = dict(key=row["key"], feat=row["feat"],
                 score={t: score(row["feat"], b["learner"], t, b["split"]) for t in TASKS})
        if row.get("feat_alt"):
            r["feat_alt"] = row["feat_alt"]
            r["score_alt"] = {t: score(row["feat_alt"], b["learner"], t, b["split"]) for t in TASKS}
        rows.append(r)
    S = pd.DataFrame({r["key"]: r["score"] for r in rows}).T[TASKS].astype(float)
    assert S.notna().all().all(), f"missing results:\n{S[S.isna().any(axis=1)]}"
    for r in rows:
        r["mean_score"] = float(S.loc[r["key"]].mean())
    return dict(learner=b["learner"], split=b["split"], rows=rows,
                best={t: S[t].idxmax() for t in TASKS})


def panel_d():
    d = G["d"]
    out = []
    for ln in d["learners"]:
        per = {}
        for t in TASKS:
            sp, ge = score(d["species"], ln["key"], t, d["split"]), score(d["genus"], ln["key"], t, d["split"])
            assert sp is not None and ge is not None, (ln["key"], t)
            per[t] = {d["split"]: dict(species=sp, genus=ge, diff=sp - ge)}
        out.append(dict(learner=ln["key"], by_task=per))
    return dict(split=d["split"], learners=out)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("list", "collect"):
        sys.exit(__doc__)
    files = sorted(set(wanted()))
    if cmd == "list":
        for f, l, t, s, need in files:
            p = path(f, l, t, s)
            print("ok     " if p.exists() else ("MISSING" if need else "absent "), p.name)
        return
    R = dict(figure=G["figure"], panels=["a", "b", "d"],
             grid_md5=hashlib.md5(open(HERE / "f01_whyoral_grid.json", "rb").read()).hexdigest(),
             bench=bench(), b=panel_b(), d=panel_d(),
             sources=[path(*x[:4]).name for x in files if path(*x[:4]).exists()])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT / "eval_pending_results.json", "w"), indent=1)
    print("wrote", OUT / "eval_pending_results.json", "from", len(R["sources"]), "result files")


if __name__ == "__main__":
    main()

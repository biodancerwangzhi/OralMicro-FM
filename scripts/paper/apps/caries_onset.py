"""应用试算（和重建任务分开）：孩子还没有龋齿时的样本，能不能预测以后发病。队列 PRJNA803343（Kahharova 2023, J Dent Res）。

样本：约 1 岁（T1）、2.5 岁（T2）、4 岁（T3）的唾液和龈上菌斑；6.5 岁再做一次临床检查。
  阳性 = 取样时无龋、以后首次查出龋：C2.5 的 T1；C4 的 T1、T2；C6.5 的 T1、T2、T3。
  阴性 = 到 6.5 岁一直无龋（CFAT）的全部时间点。
  只用 corpus split == heldout、qc == 1 的样本。
特征：旧模型（gs_hybrid 选中格，best，平均池化）、同结构未训练网络、hybrid token 的 CLR（和模型输入同一张表）、属级 CLR；
      不用训练的单指标：变形链球菌相对丰度、Shannon 指数。
评测（规则在看结果之前写定）：
  A 队列内：每个部位、每个时间点单独做，按孩子分组的分层 5 折 × 10 次重复，探针是 scripts/paper/bench/probe.py 的 fit_predict（lr）。
    报每次重复的折外 AUROC 的均值和标准差。A_pool：三个时间点合起来训练，仍在每个时间点内算 AUROC（年龄不能当捷径）。
  B 跨研究迁移：探针在 benchmark 龋齿任务（去掉本队列）上训练"现在有没有龋"，直接给本队列发病前的样本打分；
    AUROC 的区间用按孩子重抽样（1,000 次）。
  参照：现在已有龋（EC、AC）对 CFAT，同样两种做法。
usage (LAN, env fm-bench): python scripts/paper/apps/caries_onset.py --json bench/results/apps/caries_onset_old.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); sys.path.insert(0, str(HERE.parent))
import x_wgs_rehearsal as W  # noqa: E402
ROOT = W.ROOT
STUDY = "PRJNA803343"
PRE = {"T1": ["C2.5", "C4", "C6.5"], "T2": ["C4", "C6.5"], "T3": ["C6.5"]}
CUR = {"T2": ["EC", "AC"], "T3": ["EC", "AC"]}


def cohort():
    m = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, low_memory=False)
    m = m[m.study_accession == STUDY]
    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str, low_memory=False,
                     usecols=["run_accession", "sample_accession"])
    r = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    d = r[(r.study == STUDY) & (r.split == "heldout") & (r.qc == "1")].merge(rm, left_on="run", right_on="run_accession") \
        .merge(m[["sample_accession", "subject_id", "timepoint_raw", "body_site", "group"]], on="sample_accession")
    d = d.rename(columns={"timepoint_raw": "tp", "body_site": "site"})
    d["row"] = d.row.astype(int)
    assert d.groupby(["subject_id", "tp", "site"]).size().max() == 1
    return d.reset_index(drop=True)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def cv(X, y, g, reps=10):
    """按孩子分组的分层 5 折 × reps 次；返回每次重复的折外预测。"""
    P = np.zeros((reps, len(y)))
    for r in range(reps):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, g):
            P[r, te] = W.probe.fit_predict(X, y, g, tr, te, "lr", "bin", 2)[0][:, 1]
    return P


def boot(y, s, g, n=1000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(g); ix = {u: np.where(g == u)[0] for u in ug}; v = []
    for _ in range(n):
        i = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])
        if len(np.unique(y[i])) == 2:
            v.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    d = cohort()
    t = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    t = t[t.study != STUDY].reset_index(drop=True)                      # B 的训练集：其他研究的"现在有没有龋"
    mods, enc16, _, C, _, _ = W.models(dev)
    trow = np.array([C.row_of[r] for r in t.run]); rows = np.concatenate([d.row.to_numpy(), trow])
    nd = len(d)
    F = {"fm": W.embed(mods["oralfm"], enc16, rows, dev).astype(np.float64),
         "untrained": W.embed(mods["untrained"], enc16, rows, dev).astype(np.float64)}
    Xh, Xg = W.token_counts(C, rows, False), W.token_counts(C, rows, True)
    for k, X in (("clr_hybrid", Xh), ("clr_genus", Xg)):
        F[k] = W.clr(X, (X > 0).mean(0) >= 0.01)                        # 至少 1% 的样本里出现
    rel = Xh / np.maximum(Xh.sum(1, keepdims=True), 1)
    taxa = np.where(C.is_taxon)[0]; names = C.vocab.name.to_numpy()[taxa]
    sm = np.where(names == "Streptococcus mutans")[0]; assert len(sm) == 1, names[:5]
    H = -(np.where(rel > 0, rel * np.log(np.maximum(rel, 1e-300)), 0)).sum(1)
    single = {"s_mutans": rel[:, sm[0]], "shannon": H}
    yt = t.y.astype(int).to_numpy(); gt = t.split_group.to_numpy()
    out = {"study": STUDY, "n_cohort_runs": nd, "n_transfer_train": int(len(t)), "transfer_train_studies": int(t.study.nunique()),
           "res": []}
    # B 的探针每个特征只训练一次
    tr, te = nd + np.arange(len(t)), np.arange(nd)
    yall = np.concatenate([np.zeros(nd, int), yt]); gall = np.concatenate([d.subject_id.to_numpy(), gt])
    SB = {k: W.probe.fit_predict(F[k], yall, gall, tr, te, "lr", "bin", 2)[0][:, 1] for k in F}
    for task, POS in (("pre_onset", PRE), ("current", CUR)):
        for site in ("saliva", "supragingival_plaque"):
            S = {}
            for tp, pos in POS.items():
                s = d[(d.site == site) & (d.tp == tp) & d.group.isin(pos + ["CFAT"])]
                S[tp] = (s.index.to_numpy(), s.group.isin(pos).astype(int).to_numpy(), s.subject_id.to_numpy())
            ia = np.concatenate([S[tp][0] for tp in S]); ya = np.concatenate([S[tp][1] for tp in S])
            ga = np.concatenate([S[tp][2] for tp in S]); tpa = np.concatenate([[tp] * len(S[tp][0]) for tp in S])
            for k in list(F) + list(single):
                Pp = cv(F[k][ia], ya, ga) if k in F else None           # A_pool
                for tp, (i, y, g) in S.items():
                    r = dict(task=task, site=site, tp=tp, feat=k, n_pos=int(y.sum()), n_neg=int((1 - y).sum()))
                    if k in F:
                        A = [auc(y, p) for p in cv(F[k][i], y, g)]
                        r.update(A=float(np.mean(A)), A_sd=float(np.std(A)))
                        Ap = [auc(y, p[tpa == tp]) for p in Pp]
                        r.update(A_pool=float(np.mean(Ap)), A_pool_sd=float(np.std(Ap)))
                        r.update(B=auc(y, SB[k][i]), B_ci=boot(y, SB[k][i], g))
                    else:
                        r.update(raw=auc(y, single[k][i]), raw_ci=boot(y, single[k][i], g))
                    out["res"].append(r)
                    print(json.dumps({q: (round(v, 3) if isinstance(v, float) else v) for q, v in r.items()}), flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
    print("DONE_CARIES_ONSET", flush=True)


if __name__ == "__main__":
    main()

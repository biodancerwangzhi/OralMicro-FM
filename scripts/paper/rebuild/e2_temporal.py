"""E2（重建任务）：零样本预测同一个人下一个样本里会新出现哪些菌（col），以及哪些菌会消失（drop，只作参考）。

算法照搬 scripts/c_model_pretraining/t01_temporal.py（已归档），改了三处：
  1. 模型用 paperlib.load 加载，语料用模型自己的语料（16S_subj_v1），可以用 GPU；
  2. 样本对只取语料 split == heldout 的 run（val 参与过选型，不用）；
  3. 不建大表，每个样本对当场算 AUROC；不做有监督的那几行。
分数（都不用标签）：
  fm / untrained   col：所有被遮位置上预测分布的平均，取对数；drop：这个菌被遮住时模型给它的对数概率
  knn_*            预训练 train 样本里最近的 k 个邻居中含这个菌的加权比例（Hellinger 或有无，k = 20 / 100）
  studyprev        同一研究其他人的前一个样本里含这个菌的比例
  cooc             前一个样本里各个菌 t 的 P(菌 | t) 的平均（train 样本上统计）
  prev             train 样本里含这个菌的比例
  abund            前一个样本里的相对丰度（只用于 drop）
指标：每个样本对内部算 AUROC，先在研究内平均，再对研究平均。

usage (LAN, env fm-bench): python scripts/paper/rebuild/e2_temporal.py --run RUN_DIR --json OUT.json [--device cuda]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
sys.path.insert(0, str(HERE))
import t01_lib as T  # noqa: E402  （time_key、SITE_WORDS、train_stats、knn_scores：从 t01_temporal.py 原样拷出）


def build_pairs(C, max_per_subject=3):
    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", low_memory=False,
                     usecols=["run_accession", "sample_accession"])
    sm = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", low_memory=False,
                     usecols=["sample_accession", "body_site", "subject_id", "timepoint_raw", "collection_date"])
    r = C.runs.merge(rm, left_on="run", right_on="run_accession").merge(sm, on="sample_accession")
    r = r[(r.qc == 1) & (r.split == "heldout") & r.subject_id.notna()]
    r = r[~r.timepoint_raw.fillna("").astype(str).str.contains(T.SITE_WORDS)]
    r = r.sort_values("depth", ascending=False).drop_duplicates("sample_accession")
    r["body_site"] = r.body_site.fillna("na")
    r["tid"] = r.timepoint_raw.fillna("").astype(str) + "|" + r.collection_date.fillna("").astype(str)
    r = r[r.tid != "|"]
    pairs = []
    for (st, sub, site, reg, plt), g in r.groupby(["study", "subject_id", "body_site", "region", "platform"]):
        g = g.drop_duplicates("tid")                     # 同一个时间标签出现两次是重复样本，不是时间步
        if len(g) < 2:
            continue
        keys = [T.time_key(a, b) for a, b in zip(g.timepoint_raw, g.collection_date)]
        g = g.iloc[sorted(range(len(g)), key=keys.__getitem__)]
        for i in range(min(len(g) - 1, max_per_subject)):
            pairs.append(dict(study=st, subject=sub, site=site, a=int(g.row.iloc[i]), b=int(g.row.iloc[i + 1]),
                              ta=g.tid.iloc[i], tb=g.tid.iloc[i + 1]))
    return pd.DataFrame(pairs)


@torch.no_grad()
def fm_scores(model, enc, C, rows, dev, K=8, batch=64, seed=0, sp_only=False):
    """每个 run：各个菌被遮住时模型给它自己的对数概率（own），以及所有被遮位置预测分布的平均的对数（mix）。"""
    tax = torch.from_numpy(C.is_species if sp_only else C.is_taxon).to(dev)   # sp_only：只遮种级 token，只在种级 token 上归一化
    own, mix, cnt, items = {}, {}, {}, []

    def flush():
        b = {k: v.to(dev) for k, v in collate([it for it, _ in items]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model.tok_head(model(b))
        lp = lg.float().masked_fill(~tax, -1e9).log_softmax(-1)      # 只在菌 token 上归一化
        for j, (it, (r, sel)) in enumerate(items):
            p = lp[j, torch.as_tensor(sel, device=dev)]
            tid = it["tid"][sel]
            own.setdefault(r, {}).update(zip(tid.tolist(), p[torch.arange(len(sel)), torch.as_tensor(tid, device=dev)].tolist()))
            mix[r] = mix.get(r, 0) + p.exp().sum(0).double().cpu().numpy()
            cnt[r] = cnt.get(r, 0) + len(sel)
        items.clear()

    for r in rows:
        x = enc.encode(int(r))
        cand = np.where(x["is_tax"])[0]
        if sp_only:
            cand = cand[C.is_species[x["id"][cand]]]
        k = min(K, len(cand))
        grp = np.random.default_rng(seed * 1_000_003 + int(r)).permutation(len(cand)) % k
        for g in range(k):
            sel = cand[grp == g]
            it = dict(x, id=x["id"].copy(), bin=x["bin"].copy(), tid=x["id"])
            it["id"][sel] = enc.mask_id
            if enc.has_bin:
                it["bin"][sel] = enc.mask_bin
            items.append((it, (int(r), sel)))
            if len(items) >= batch:
                flush()
    if items:
        flush()
    return own, {r: np.log(np.maximum(v / cnt[r], 1e-12)) for r, v in mix.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="last", choices=["best", "last"])
    ap.add_argument("--json", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--prior-runs", type=int, default=40000)
    ap.add_argument("--limit", type=int, default=0, help="调试：只用前 N 个样本对")
    ap.add_argument("--sp-only", action="store_true",
                    help="只看种级 token：样本里的菌、候选菌、被遮位置、归一化都只算种级（属级 token 只当上下文）；种级 / 混合输入可以用同一把尺子比")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model, enc, args, C, _ = PL.load(a.run, ckpt=a.ckpt, dev=dev)       # last：遮盖预测，和图 3 b 一样
    unt = PL.load(a.run, C=C, trained=False, seed=0, dev=dev)[0]

    P = build_pairs(C)
    view = {}
    for r in np.unique(P[["a", "b"]].to_numpy()):
        x = enc.encode(int(r))
        ids = x["id"][x["is_tax"]]
        view[int(r)] = (ids[C.is_species[ids]] if a.sp_only else ids, len(x["id"]) >= enc.max_len)
    # 任何一个 run 被长度上限截断的样本对去掉，这样"没有"一定是编码后的菌表里没有
    P = P[[not view[x][1] and not view[y][1] and len(view[x][0]) >= 3 for x, y in zip(P.a, P.b)]].reset_index(drop=True)
    if a.limit:
        P = P.head(a.limit)
    P["pid"] = np.arange(len(P))
    print(f"{len(P)} pairs, {P.study.nunique()} studies, {P.subject.nunique()} subjects [{time.time()-t0:.0f}s]", flush=True)

    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    pool = np.where(ok & (split == "train"))[0]
    tr = np.sort(np.random.default_rng(0).choice(pool, min(a.prior_runs, len(pool)), replace=False))
    prev, cond = T.train_stats(C, tr)
    lprev = np.log(prev + 1e-6)
    taxon_ids = np.where((C.is_species if a.sp_only else C.is_taxon) & (prev > 0))[0]

    st_cnt, st_n, sub_vec = {}, {}, {}                      # 研究内出现率：只用其他人的前一个样本
    for st, g in P.drop_duplicates(["study", "subject"]).groupby("study"):
        for s, r in zip(g.subject, g.a):
            v = np.zeros(C.V); v[view[int(r)][0]] = 1
            sub_vec[(st, s)] = v
        st_cnt[st] = sum(sub_vec[(st, s)] for s in g.subject)
        st_n[st] = len(g)

    a_runs = np.unique(P.a.to_numpy())
    S = {k: v for k, v in T.knn_scores(C, a_runs, pool).items()}
    print(f"kNN over {len(pool):,} train runs [{time.time()-t0:.0f}s]", flush=True)
    a_sorted = a_runs[np.argsort([len(view[int(r)][0]) for r in a_runs])]
    FM = {}
    for k, m in (("fm", model), ("untrained", unt)):
        FM[k] = fm_scores(m, enc, C, a_sorted, dev, K=a.K, sp_only=a.sp_only)
        print(f"scored {k} [{time.time()-t0:.0f}s]", flush=True)

    per = {"col": {}, "drop": {}}

    def add(task, name, st, y, s):
        if 0 < y.sum() < len(y):
            per[task].setdefault(name, []).append((st, roc_auc_score(y, s)))

    for p in P.itertuples():
        ta, tb = view[p.a][0], view[p.b][0]
        sa = set(ta.tolist())
        cnt = {}                                            # 编码后的菌的读数（折到属的 token 读数相加）
        for t, c in zip(*C.run_tokens(p.a)):
            t = int(t) if int(t) in sa else int(C.to_genus[t])
            cnt[t] = cnt.get(t, 0) + int(c)
        depth = max(int(C.runs.depth.iloc[p.a]), 1)
        n_o = st_n[p.study] - 1
        stp = (st_cnt[p.study] - sub_vec[(p.study, p.subject)]) / n_o if n_o > 0 else prev   # 研究里只有一个人：退回全局出现率
        co = cond[ta].mean(0)
        inb = np.zeros(C.V, bool); inb[tb] = True
        ina = np.zeros(C.V, bool); ina[ta] = True
        cand = taxon_ids[~ina[taxon_ids]]
        own, mix = {k: v[0][p.a] for k, v in FM.items()}, {k: v[1][p.a] for k, v in FM.items()}
        yc, yd = inb[cand].astype(int), (~inb[ta]).astype(int)
        base = {"prev": lprev, "studyprev": stp, "cooc": co, **{k: v[p.a] for k, v in S.items()}}
        for k, v in base.items():
            add("col", k, p.study, yc, v[cand]); add("drop", k, p.study, yd, -v[ta])
        add("drop", "abund", p.study, yd, -np.array([np.log10(max(cnt.get(int(t), 1), 1) / depth) for t in ta]))
        for k in FM:
            add("col", k, p.study, yc, mix[k][cand])
            add("drop", k, p.study, yd, -np.array([own[k].get(int(t), np.nan) for t in ta]))

    res = {"run": str(a.run), "ckpt": a.ckpt, "corpus": args.corpus, "n_pairs": int(len(P)), "n_studies": int(P.study.nunique()),
           "n_subjects": int(P.subject.nunique()), "K": a.K, "sp_only": bool(a.sp_only), "tasks": {}}
    for task, d in per.items():
        res["tasks"][task] = {}
        for name, v in d.items():
            s = pd.DataFrame(v, columns=["study", "auc"]).groupby("study").auc.mean()
            res["tasks"][task][name] = dict(auc=round(float(s.mean()), 4), n_studies=int(len(s)), n_pairs=int(len(v)))
            print(f"{task:4s} {name:12s} AUROC {s.mean():.4f}  ({len(s)} studies, {len(v)} pairs)", flush=True)
    knn = {k: v["auc"] for k, v in res["tasks"]["col"].items() if k.startswith("knn")}
    res["col_fm"], res["col_untrained"] = res["tasks"]["col"]["fm"]["auc"], res["tasks"]["col"]["untrained"]["auc"]
    res["col_best_knn"], res["col_best_knn_name"] = max(knn.values()), max(knn, key=knn.get)
    res["col_studyprev"] = res["tasks"]["col"]["studyprev"]["auc"]
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1)
    print(f"wrote {a.json} [{time.time()-t0:.0f}s]\nDONE_E2", flush=True)


if __name__ == "__main__":
    main()

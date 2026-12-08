"""探究实验（不是正式图）：按图 1 提出的三个问题，看现在的预训练模型到底学到了没有。
模型：默认用 species 版选定格 runs_paper/gs/selected.json；--run 可换成别的训练目录（例如 hybrid 网格的格子）。

  1 种级分辨：读出 top 30 种 vs top 30 属的 R²；同属两种的 log 比值能否读出（属级特征原则上读不出）；
    caries 里 S. mutans / S. sanguinis；遮盖恢复的错误拆成 对 / 同属错种 / 别的属，和"已知属、挑种"的准确率
  2 V 区不变性：同一 study 里有多个 V 区时，近邻有多少是同 V 区（减去随机期望）；
    同一受试者在两个 V 区都测过的，最近邻是不是他自己的另一份
  3 模拟折叠：V3–V4 的 benchmark run，把在目标 V 区（V4、V1-V2）分不到种的种折到属级；
    原始 vs 折叠的余弦、以折叠样本检索原始样本的 top1、原始上训练的探针在折叠样本上掉多少

usage (LAN, fm-bench):
  python scripts/paper/eval_pending/x_oralcheck_run.py [--run DIR] [--tag NAME] [--only 1,2,3] [--device cuda] [--no-reg]
输出 runs_paper/x_oralcheck/<tag>.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "lib"))
import paperlib as PL  # noqa: E402
from model import collate  # noqa: E402
from benchlib import load_runs, load_names, load_counts, TASKS_DIR, FEAT, EMB, kind_of, task_list  # noqa: E402

from sklearn.linear_model import LogisticRegression, RidgeCV  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, r2_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

SEED = 20261117
REF_EMB = {"MGM2-large": "mgm2_large_base_mean_pool", "Susagi-large": "susagi_large_mean",
           "MGM": "mgm_base_mean", "Waypoint-170M": "wp170m_base_mean"}


def clr(X, pc=0.5):
    L = np.log(X + pc)
    return L - L.mean(1, keepdims=True)


def rel(X):
    return X / np.maximum(X.sum(1, keepdims=True), 1)


# ── FM 嵌入（可以替换某个 run 的 token） ─────────────────────────────────────
@torch.no_grad()
def embed_rows(model, enc, C, rows, dev, override=None, batch=128):
    """override: row -> (tok, cnt)，用来送进折叠后的样本；编码规则和模型自己的完全一样。"""
    orig = C.run_tokens
    out = []
    try:
        for s in range(0, len(rows), batch):
            items = []
            for r in rows[s:s + batch]:
                if override is not None:
                    C.run_tokens = orig          # override 自己要读原始 token，不能读到上一个样本的替换
                    t = override(int(r))
                    C.run_tokens = lambda _r, t=t: t
                items.append(enc.encode(int(r)))
            b = {k: v.to(dev) for k, v in collate(items).items()}
            out.append(model.pool(model(b), b)["mean"].float().cpu().numpy())
    finally:
        C.run_tokens = orig
    return np.concatenate(out)


# ── 探针 ─────────────────────────────────────────────────────────────────────
def probe_cv(X, y, folds, kind, Xte_alt=None):
    """study 分组的 5 折（task tsv 的 fold_grp）。返回原始测试分数；Xte_alt 给了就再算一次：同一个探针，测试集换成 Xte_alt。"""
    pred, pred_alt = np.empty(len(y), object if kind == "mc" else float), np.empty(len(y), object if kind == "mc" else float)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        sc = StandardScaler().fit(X[tr])
        if kind == "reg":
            m = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(sc.transform(X[tr]), y[tr])
            p = lambda Z: m.predict(sc.transform(Z))
        else:
            m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            p = (lambda Z: m.predict_proba(sc.transform(Z))[:, 1]) if kind == "bin" else (lambda Z: m.predict(sc.transform(Z)))
        pred[te] = p(X[te])
        if Xte_alt is not None:
            pred_alt[te] = p(Xte_alt[te])

    def sc_(pp):
        if kind == "bin":
            return float(roc_auc_score(y, pp.astype(float)))
        if kind == "mc":
            return float(balanced_accuracy_score(y, pp))
        return float(r2_score(y, pp.astype(float)))
    return sc_(pred), (sc_(pred_alt) if Xte_alt is not None else None)


def ridge_r2(X, Y, groups, k=5):
    """多个目标一起，study 分组 k 折；每个目标的 R²。"""
    P = np.zeros_like(Y)
    for tr, te in GroupKFold(k).split(X, groups=groups):
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(sc.transform(X[tr]), Y[tr])
        P[te] = m.predict(sc.transform(X[te])).reshape(len(te), -1)
    return [float(r2_score(Y[:, j], P[:, j])) for j in range(Y.shape[1])]


# ── 共用数据 ─────────────────────────────────────────────────────────────────
def setup(a):
    run = Path(a.run) if a.run else Path(json.load(open(ROOT / "runs_paper/gs/selected.json"))["run"])
    model, enc, args, C, _ = PL.load(run, dev=a.device)
    un = PL.load(run, C=C, trained=False, seed=0, dev=a.device)[0]
    runs = load_runs()
    rows = np.array([C.row_of[r] for r in runs])
    sp = load_names("species"); gn = load_names("genus")
    Xs, Xg = load_counts("species"), load_counts("genus")
    lin = pd.read_csv(f"{FEAT}/species_lineage.tsv", sep="\t", keep_default_na=False).set_index("species").loc[sp]
    meta = C.runs.set_index("row").loc[rows, ["run", "study", "region"]].reset_index(drop=True)
    D = dict(run=run, model=model, un=un, enc=enc, args=args, C=C, runs=runs, rows=rows, sp=sp, gn=gn,
             Xs=Xs, Xg=Xg, lin=lin, meta=meta, resolved=lin.resolved.astype(str).eq("True").to_numpy())
    # 全部 benchmark 样本的嵌入：FM（这个模型 + 未训练对照）、计数表、通用参考模型
    t0 = time.time()
    cache = ROOT / "runs_paper/x_oralcheck" / f"{a.tag}_emb.npz"      # 只是缓存，换模型就换 tag
    if cache.exists():
        z = np.load(cache)
        feats = {"OralMicro-FM": z["fm"], "untrained": z["un"]}
    else:
        feats = {"OralMicro-FM": embed_rows(model, enc, C, rows, a.device),
                 "untrained": embed_rows(un, enc, C, rows, a.device)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, fm=feats["OralMicro-FM"], un=feats["untrained"])
    print(f"embedded {len(rows)} bench runs x2 in {time.time() - t0:.0f}s", flush=True)
    feats["CLR species only"] = clr(Xs[:, D["resolved"]])
    feats["CLR species+genus-level"] = clr(Xs)
    feats["CLR genus"] = clr(Xg)
    for k, f in REF_EMB.items():
        p = Path(EMB) / f"{f}.npy"
        if p.exists():
            feats[k] = np.load(p).astype(np.float32)
    D["feats"] = feats
    # 和 f03 正式嵌入核对（只对默认模型）
    p = ROOT / "runs_paper/f03/emb/f03_selected_mean.npy"
    if not a.run and p.exists():
        E = np.load(p)
        F = feats["OralMicro-FM"]
        nz = np.abs(E).sum(1) > 0
        cs = (E[nz] * F[nz]).sum(1) / np.linalg.norm(E[nz], axis=1) / np.linalg.norm(F[nz], axis=1)
        print(f"check vs f03 embedding: median cosine {np.median(cs):.5f} ({(~nz).sum()} empty runs)", flush=True)
    return D


# ── 1 种级分辨 ───────────────────────────────────────────────────────────────
def check1(D, a):
    out = {}
    meta, Xs, Xg, lin, res = D["meta"], D["Xs"], D["Xg"], D["lin"], D["resolved"]
    groups = meta.study.to_numpy()
    R_s, R_g = rel(Xs), rel(Xg)
    top_s = np.where(res)[0][np.argsort(-R_s[:, res].mean(0))[:30]]
    top_g = np.argsort(-R_g.mean(0))[:30]
    Ys, Yg = np.log10(R_s[:, top_s] + 1e-5), np.log10(R_g[:, top_g] + 1e-5)
    # 同属两种的 log 比值：每个属取平均丰度最高的两个种，两种都在 ≥20% 样本里出现
    prev = (Xs > 0).mean(0)
    pairs = []
    for g, s in lin[res].reset_index().groupby("genus"):
        idx = [int(np.where(D["sp"] == n)[0][0]) for n in s.species]
        idx = [i for i in sorted(idx, key=lambda i: -R_s[:, i].mean()) if prev[i] >= 0.2][:2]
        if len(idx) == 2:
            pairs.append(idx)
    out["pairs"] = [[D["sp"][i], D["sp"][j]] for i, j in pairs]
    out["readout"] = {}
    for name, X in D["feats"].items():
        r_s, r_g = ridge_r2(X, Ys, groups), ridge_r2(X, Yg, groups)
        rp = []
        for i, j in pairs:      # 只用两种合计 ≥ 20 reads 的样本
            m = (Xs[:, i] + Xs[:, j]) >= 20
            y = np.log((Xs[m, i] + 0.5) / (Xs[m, j] + 0.5))
            rp.append(ridge_r2(X[m], y[:, None], groups[m])[0])
        out["readout"][name] = dict(species_r2_median=float(np.median(r_s)), genus_r2_median=float(np.median(r_g)),
                                    pair_ratio_r2=rp, pair_ratio_r2_median=float(np.median(rp)) if rp else None)
        print(f"[1] {name:26s} species R2 {np.median(r_s):.3f}  genus R2 {np.median(r_g):.3f}  "
              f"within-genus ratio R2 {np.median(rp):.3f} ({len(rp)} pairs)", flush=True)

    # caries：S. mutans / S. sanguinis
    t = pd.read_csv(f"{TASKS_DIR}/caries.tsv", sep="\t")
    pos = {r: i for i, r in enumerate(D["runs"])}
    ii = np.array([pos[r] for r in t.run])
    im, isg = (int(np.where(D["sp"] == n)[0][0]) for n in ("Streptococcus mutans", "Streptococcus sanguinis"))
    ratio = np.log((Xs[ii, im] + 0.5) / (Xs[ii, isg] + 0.5))
    y = t.y.to_numpy()
    car = dict(n=int(len(ii)), mutans_detected=float((Xs[ii, im] > 0).mean()),
               auc_true_ratio=float(roc_auc_score(y, ratio)),
               auc_streptococcus_genus=float(roc_auc_score(y, np.log10(R_g[ii, list(D["gn"]).index("Streptococcus")] + 1e-5))),
               ratio_r2={})
    for name, X in D["feats"].items():
        car["ratio_r2"][name] = ridge_r2(X[ii], ratio[:, None], t.study.to_numpy())[0]
    out["caries_mutans_sanguinis"] = car
    print(f"[1] caries mutans/sanguinis: AUC of the true ratio {car['auc_true_ratio']:.3f}; readout R2 "
          + ", ".join(f"{k} {v:.3f}" for k, v in car["ratio_r2"].items()), flush=True)

    # 遮盖恢复的错误拆分（验证集 run）
    C, enc = D["C"], D["enc"]
    ok = (C.runs.qc == 1).to_numpy() & (C.runs.split == "val").to_numpy()
    va = np.random.default_rng(SEED).choice(np.where(ok)[0], 3000, replace=False)
    tr = np.where((C.runs.qc == 1).to_numpy() & (C.runs.split == "train").to_numpy())[0]
    seg = np.concatenate([np.arange(C.offsets[r], C.offsets[r + 1]) for r in tr[::10]])
    freq = np.bincount(C.tok[seg], minlength=C.V).astype(float)      # 训练集里每个 token 的样本数（1/10 抽样）
    gid = C.to_genus
    out["recover"] = {}
    for tag, mdl in (("OralMicro-FM", D["model"]), ("untrained", D["un"])):
        cnt = dict(n=0, exact=0, same_genus=0, other_taxon=0, non_taxon=0, wg_n=0, wg_model=0, wg_prior=0)
        for s in range(0, len(va), 128):
            items, metas = [], []
            for r in va[s:s + 128]:
                rng = np.random.default_rng(SEED + int(r))
                x0 = enc.encode(int(r))
                x = enc.mask_mlm(x0, rng, p=0.15)
                sel = np.where(x["tok_y"] != -100)[0]
                x["id"] = x0["id"].copy(); x["id"][sel] = enc.mask_id
                items.append(x); metas.append((sel, x0["id"][sel]))
            b = {k: v.to(a.device) for k, v in collate(items).items()}
            with torch.no_grad():
                lg = mdl.tok_head(mdl(b)).float().cpu().numpy()
            for j, (sel, true) in enumerate(metas):
                q = lg[j, sel]
                pr = q.argmax(1)
                cnt["n"] += len(sel)
                cnt["exact"] += int((pr == true).sum())
                tx = C.is_taxon[pr]
                same = tx & (pr != true) & (gid[pr] == gid[true]) & (gid[true] > 0)
                cnt["same_genus"] += int(same.sum())
                cnt["non_taxon"] += int((~tx).sum())
                cnt["other_taxon"] += int((tx & (pr != true) & ~same).sum())
                for k, t_ in enumerate(true):     # 已知属：只在同属的种里挑
                    if not C.is_species[t_]:
                        continue
                    cand = np.where(C.is_species & (gid == gid[t_]))[0]
                    if len(cand) < 2:
                        continue
                    cnt["wg_n"] += 1
                    cnt["wg_model"] += int(cand[q[k, cand].argmax()] == t_)
                    cnt["wg_prior"] += int(cand[freq[cand].argmax()] == t_)
        n = cnt["n"]
        r = {k: cnt[k] / n for k in ("exact", "same_genus", "other_taxon", "non_taxon")}
        r.update(n_positions=n, within_genus_n=cnt["wg_n"], within_genus_model=cnt["wg_model"] / cnt["wg_n"],
                 within_genus_most_common=cnt["wg_prior"] / cnt["wg_n"])
        out["recover"][tag] = r
        print(f"[1] recover {tag}: exact {r['exact']:.3f} same-genus {r['same_genus']:.3f} other {r['other_taxon']:.3f} "
              f"| genus given: model {r['within_genus_model']:.3f} vs most-common {r['within_genus_most_common']:.3f}",
              flush=True)
    return out


# ── 2 V 区不变性 ─────────────────────────────────────────────────────────────
def check2(D, a):
    meta = D["meta"]
    out = {}
    reg = meta.region.to_numpy()
    # 多 V 区 study：每个 V 区 ≥ 10 个 run，至少两个 V 区
    st = []
    for s, g in meta[meta.region != "other"].groupby("study"):
        vc = g.region.value_counts()
        if (vc >= 10).sum() >= 2:
            st.append((s, g.index[g.region.isin(vc.index[vc >= 10])].to_numpy()))
    # 同一受试者在两个 V 区都有 run（只看 benchmark 的 task 表里有受试者号的）
    subj = {}
    for t in task_list():
        tt = pd.read_csv(f"{TASKS_DIR}/{t}.tsv", sep="\t", usecols=["run", "subject"])
        subj.update(dict(zip(tt.run, tt.subject)))
    meta = meta.assign(subject=meta.run.map(subj))
    pair_idx = []
    for s, idx in st:
        g = meta.loc[idx]
        for _, h in g.groupby("subject"):
            if h.region.nunique() >= 2:
                pair_idx.append(h.index.to_numpy())
    out["multi_region_studies"] = [dict(study=s, n=int(len(i)), regions=meta.region[i].value_counts().to_dict())
                                   for s, i in st]
    out["subjects_multi_region"] = len(pair_idx)
    feats = dict(D["feats"])
    if a.no_reg:     # 同样的模型，前缀里去掉 [REG:x]（c.tech 第 0 列），和训练时 tech_drop 一样是整个删掉
        C, sub = D["C"], np.unique(np.concatenate([i for _, i in st]))
        orig = C.tech
        C.tech = orig[:, 1:]
        try:
            for tag, mdl in (("OralMicro-FM", D["model"]), ("untrained", D["un"])):
                Z = np.zeros_like(feats[tag])
                Z[sub] = embed_rows(mdl, D["enc"], C, D["rows"][sub], a.device)
                feats[f"{tag} (no REG)"] = Z
        finally:
            C.tech = orig
    out["by_feature"] = {}
    for name, X in feats.items():
        excess, hit, n_pair = [], 0, 0
        for s, idx in st:
            Z = X[idx]
            Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
            k = min(10, len(idx) - 1)
            nb = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
            r = reg[idx]
            same = (r[nb] == r[:, None]).mean(1)
            vc = pd.Series(r).value_counts()
            chance = (vc[r].to_numpy() - 1) / (len(r) - 1)
            excess.append(float((same - chance).mean()))
            pos = {v: j for j, v in enumerate(idx)}
            for p in pair_idx:
                if p[0] not in pos:
                    continue
                for u in p:      # 最近邻（同 study 里）是同一受试者在另一个 V 区的 run 吗
                    first = idx[nb[pos[u], 0]]
                    n_pair += 1
                    hit += int(first in p and reg[first] != reg[u])
        out["by_feature"][name] = dict(same_region_excess_mean=float(np.mean(excess)), per_study=excess,
                                       subject_cross_region_top1=hit / n_pair if n_pair else None,
                                       subject_cross_region_n=n_pair)
        print(f"[2] {name:26s} same-region excess {np.mean(excess):+.3f} ({len(st)} studies)  "
              f"same subject other region top1 {hit / max(n_pair, 1):.3f} (n {n_pair})", flush=True)
    return out


# ── 3 模拟折叠 ───────────────────────────────────────────────────────────────
def check3(D, a):
    C, meta, Xs, lin, res = D["C"], D["meta"], D["Xs"], D["lin"], D["resolved"]
    src = "V3-V4"
    I = np.where(meta.region.to_numpy() == src)[0]
    rows = D["rows"][I]
    sp = list(D["sp"])
    un_col = {g: sp.index(f"{g} (unresolved)") for g in lin.genus.unique() if f"{g} (unresolved)" in sp}
    out = {"source_region": src, "n_runs": int(len(I)), "targets": {}}
    tasks = {}
    for t in task_list():
        tt = pd.read_csv(f"{TASKS_DIR}/{t}.tsv", sep="\t")
        tt = tt[tt.run.isin(set(meta.run[I]))]
        if len(tt) >= 200 and tt.fold_grp.nunique() >= 3 and tt.y.nunique() >= 2:
            tasks[t] = tt
    pos = {r: j for j, r in enumerate(meta.run[I])}
    for tgt in a.targets.split(","):
        m = C.resolvable[tgt]
        # 计数表：在目标 V 区分不到种的种，读数并入它属的 "(unresolved)" 列
        fold_c = np.array([res[j] and not m[C.id[lin.hmt.iloc[j]]] for j in range(len(sp))])
        Xf = Xs[I].copy()
        for j in np.where(fold_c)[0]:
            g = lin.genus.iloc[j]
            if g in un_col:
                Xf[:, un_col[g]] += Xf[:, j]
            Xf[:, j] = 0
        folded_reads = float(np.median(Xs[I][:, fold_c].sum(1) / np.maximum(Xs[I].sum(1), 1)))

        def fold_tok(r):
            t, c = C.run_tokens(r)
            t = t.astype(np.int64)
            bad = C.is_species[t] & ~m[t]
            return np.where(bad, C.to_genus[t], t), c
        orig = {k: v[I] for k, v in D["feats"].items() if k not in REF_EMB}
        fold = {"OralMicro-FM": embed_rows(D["model"], D["enc"], C, rows, a.device, override=fold_tok),
                "untrained": embed_rows(D["un"], D["enc"], C, rows, a.device, override=fold_tok),
                "CLR species only": clr(Xf[:, res]), "CLR species+genus-level": clr(Xf),
                "CLR genus": orig["CLR genus"]}            # 属级表不受折叠影响
        T = dict(species_folded=int(fold_c.sum()), median_read_share_folded=folded_reads, by_feature={})
        for name in orig:
            A, B = orig[name], fold[name]
            nrm = lambda Z: Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
            na, nb_ = nrm(A), nrm(B)
            cos = (na * nb_).sum(1)
            # 检索：每个折叠样本在全部原始样本里找最像的
            top1 = []
            for s in range(0, len(nb_), 2048):
                top1.append((nb_[s:s + 2048] @ na.T).argmax(1) == np.arange(s, min(s + 2048, len(nb_))))
            pr = {}
            for t, tt in tasks.items():
                j = np.array([pos[r] for r in tt.run])
                k = kind_of(t)
                y = tt.y.to_numpy() if k != "reg" else tt.y.astype(float).to_numpy()
                s0, s1 = probe_cv(A[j], y, tt.fold_grp.to_numpy(), k, Xte_alt=B[j])
                pr[t] = dict(n=int(len(j)), orig=s0, folded=s1)
            T["by_feature"][name] = dict(cos_median=float(np.median(cos)), retrieval_top1=float(np.concatenate(top1).mean()),
                                         probe=pr)
            print(f"[3] {src}->{tgt} {name:26s} cos {np.median(cos):.3f} top1 {np.concatenate(top1).mean():.3f}  "
                  + "  ".join(f"{t} {v['orig']:.3f}->{v['folded']:.3f}" for t, v in pr.items()), flush=True)
        out["targets"][tgt] = T
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--tag", default="species_selected")
    ap.add_argument("--only", default="1,2,3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--targets", default="V4,V1-V2", help="检查 3 的目标 V 区，逗号分隔")
    ap.add_argument("--no-reg", action="store_true", help="检查 2 另外算一遍去掉 [REG] 前缀的 FM / 未训练嵌入")
    a = ap.parse_args()
    t0 = time.time()
    D = setup(a)
    R = dict(run=str(D["run"]), tax=D["args"].tax, written=time.strftime("%Y-%m-%d %H:%M"),
             features=list(D["feats"]), exploratory=True)
    for k, f in (("1", check1), ("2", check2), ("3", check3)):
        if k in a.only.split(","):
            R[f"check{k}"] = f(D, a)
    p = ROOT / "runs_paper/x_oralcheck" / f"{a.tag}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(p, "w"), indent=1, default=float)
    print(f"wrote {p} in {time.time() - t0:.0f}s")

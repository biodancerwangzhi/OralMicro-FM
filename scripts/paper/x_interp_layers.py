"""计算清单.md 第 1-3 层的分析，读 x_heldout_dump.py 的输出，不训练。

usage (LAN, env fm-bench):
  python scripts/paper/x_interp_layers.py <step> [--dump /mnt/data/oralfm/interp/heldout_v1] [--out runs_paper/interp]
steps:
  check    dump 完整性（行数、与 bench 向量逐位一致、截断）
  sample   heldout 按研究分层抽约 2 万条 -> sample20k.tsv
  l3a      补全：model vs EASE / 频率，按训练流行度分档
  l3b      典型性：pll_mean 区分 健康/疾病、16S/WGS、qc1/qc0，控制深度与种数
  l1       同一个菌换样本：方差分解 + 每种内探针（部位、疾病、区域、平台、深度），对照 untrained / 丰度
  l2       样本向量：heldout 任务探针（对照 CLR）、同人稳定、同 DNA 稳定
  l3c      缺了谁：删掉目标属 + 加一个遮住的探查位，伙伴丰度 vs 模型给目标的概率
  l1d      WGS 功能：同一种在两样本间的通路差异 vs 向量差异
  inv4     第 4 层干预研究清点（只列数，不算）
每个 step 写 <out>/<step>.json（+ 需要时的 tsv）。
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CORPUS, BENCH_DATA, FUNC, ROOT  # noqa: E402

A = None   # argparse namespace
SEED = 0
MIN_OCC = 200          # 第 1 层：每种至少出现次数
PER_STUDY = 30         # 抽样：每研究上限


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(name, obj):
    p = Path(A.out) / f"{name}.json"
    json.dump(obj, open(p, "w"), indent=1, default=float)
    log("wrote", p)


def dump_dir(s):
    return Path(A.dump) / s


def meta_heldout():
    """heldout qc=1 runs + 元数据（run_meta_joined）"""
    r = pd.read_csv(CORPUS / "16S_subj_v1" / "runs.tsv", sep="\t")
    m = pd.read_parquet(BENCH_DATA / "run_meta_joined.parquet").drop(columns=["study"])
    return r.merge(m, on="run", how="left")


def corpus(name="16S_subj_v1"):
    from oralmicro_fm.data import Corpus
    return Corpus(CORPUS / name)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(s, float)
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(np.unique(y[ok])) == 2 else float("nan")


def within_auroc(y, s, g, min_n=10):
    """每研究内 AUROC 的平均（两类都 ≥ min_n/2 才算）"""
    out = []
    for k in np.unique(g):
        m = g == k
        if len(np.unique(y[m])) == 2 and min(np.bincount(y[m].astype(int))) >= min_n // 2:
            out.append(auroc(y[m], s[m]))
    return (float(np.nanmean(out)) if out else float("nan")), len(out)


# ---- check ---------------------------------------------------------------------------------------------

def step_check():
    res = {}
    C = corpus()
    R = C.runs
    for s, split, qc in (("s16", "heldout", 1), ("wgs", "test", 1)):
        d = dump_dir(s)
        if not (d / "runs.parquet").exists():
            res[s] = "missing"; continue
        run = pd.read_parquet(d / "runs.parquet")
        zm = np.load(d / "z_mean.npy", mmap_mode="r")
        H = np.load(d / "H_final.f16.npy", mmap_mode="r")
        tok = pd.read_parquet(d / "tokens.parquet", columns=["run", "row"])
        res[s] = {"runs": len(run), "z_rows": int(zm.shape[0]), "token_rows": len(tok), "H_rows": int(H.shape[0]),
                  "runs_truncated": int((run.n_truncated > 0).sum()), "max_truncated": int(run.n_truncated.max()),
                  "runs_no_species_scored": int((run.n_scored == 0).sum()),
                  "tok_run_order_ok": bool((tok.drop_duplicates("run").run.to_numpy() == run.run.to_numpy()).all())}
    # 与 bench 向量逐位一致（只能比 16S；bench runs 是 16S_subj_v1 的子集）
    if isinstance(res.get("s16"), dict):
        run = pd.read_parquet(dump_dir("s16") / "runs.parquet")
        zm = np.load(dump_dir("s16") / "z_mean.npy", mmap_mode="r")
        br = [l.strip() for l in open(BENCH_DATA / "feat" / "runs.txt") if l.strip()]
        be = np.load(ROOT / "bench" / "emb" / "fm_spf_sel_mean.npy", mmap_mode="r")
        bi = {r: i for i, r in enumerate(br)}
        both = [(i, bi[r]) for i, r in enumerate(run.run) if r in bi]
        rng = np.random.default_rng(SEED)
        pick = [both[k] for k in rng.choice(len(both), min(200, len(both)), replace=False)]
        diff = np.array([np.abs(zm[i] - be[j]).max() for i, j in pick])
        res["bench_match"] = {"heldout_in_bench": len(both), "checked": len(pick),
                              "identical": int((diff == 0).sum()), "max_abs_diff": float(diff.max())}
        exp = int(((R.qc == 1) & (R.split == "heldout")).sum())
        res["s16"]["expected_runs"] = exp
    save("check", res)
    print(json.dumps(res, indent=1))


# ---- sample --------------------------------------------------------------------------------------------

def step_sample():
    run = pd.read_parquet(dump_dir("s16") / "runs.parquet")
    M = meta_heldout().set_index("run")
    run = run.join(M[["body_site", "condition", "status"]], on="run")
    rng = np.random.default_rng(SEED)
    keep = []
    for st, g in run.groupby("study"):
        k = g.index.to_numpy()
        keep += list(rng.choice(k, min(PER_STUDY, len(k)), replace=False))
    S = run.loc[sorted(keep), ["run", "row", "study"]]
    S.to_csv(Path(A.out) / "sample20k.tsv", sep="\t", index=False)
    save("sample", {"runs": len(S), "studies": int(S.study.nunique()), "per_study_cap": PER_STUDY,
                    "of_heldout": len(run)})


# ---- shared: presence matrices over species tokens, as the model sees them -----------------------------

def seen_species(C, enc, rows):
    """每条 run 模型实际看到的种（区域折叠、max_len 截断之后）-> list of species-column arrays, 和 counts"""
    sp = np.where(C.is_species)[0]
    col = -np.ones(C.V, np.int64); col[sp] = np.arange(len(sp))
    out = []
    for r in rows:
        x = enc.encode(int(r))
        t = x["id"][x["is_tax"]]
        out.append(col[t[C.is_species[t]]])
    return sp, out


def ease_B(X, lam):
    G = (X.T @ X).astype(np.float64)
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = -P / np.diag(P)[None, :]
    B[np.diag_indices_from(B)] = 0
    return B


def train_stats():
    """训练集（split=train, qc=1）上模型看到的种：presence 矩阵、流行度、EASE"""
    import oralmicro_fm as ofm
    from oralmicro_fm import analysis as AN
    fm = ofm.load_pretrained(device="cpu")
    C = corpus()
    enc = AN.encoder(fm, C)
    R = C.runs
    tr = np.where(((R.split == "train") & (R.qc == 1)).to_numpy())[0]
    sp, cols = seen_species(C, enc, tr)
    X = np.zeros((len(tr), len(sp)), np.float32)
    for i, c in enumerate(cols):
        X[i, c] = 1
    prev = X.mean(0)
    B = ease_B(X, A.ease_lam)
    return fm, C, enc, sp, prev, B


# ---- l3a -----------------------------------------------------------------------------------------------

def step_l3a():
    fm, C, enc, sp, prev, B = train_stats()
    tokcol = {C.vocab.token.iat[s]: k for k, s in enumerate(sp)}
    S = pd.read_csv(Path(A.out) / "sample20k.tsv", sep="\t")
    mlm = pd.read_parquet(dump_dir("s16") / "mlm.parquet", columns=["run", "row", "token", "rank_pred", "logp"])
    mlm = mlm[mlm.run.isin(S.run)]
    log("l3a slots", len(mlm))
    _, cols = seen_species(C, enc, S.row.to_numpy())
    vis = dict(zip(S.run, cols))
    # EASE / 频率的候选 = 样本中看不到的种 + 被遮的那个（已看到的其他种不参与排名）；
    # 模型的 rank_pred 是在全部种上排的（dump 里没存分布），所以这个比较对模型偏保守
    e_rank = np.zeros(len(mlm), np.int64); f_rank = np.zeros(len(mlm), np.int64)
    runs = mlm.run.to_numpy(); toks = mlm.token.map(tokcol).to_numpy()
    idx = pd.Series(np.arange(len(mlm))).groupby(runs).indices
    for r, ii in idx.items():
        c = vis[r]
        xb = B[c].sum(0)                                 # x @ B, x = 该 run 看到的全部种
        J = toks[ii]
        Smat = xb[None, :] - B[J]                        # 去掉被遮的那个种自己
        st = Smat[np.arange(len(J)), J]
        Smat[:, c] = -np.inf
        e_rank[ii] = (Smat > st[:, None]).sum(1) + 1
        fv = np.zeros(len(sp), bool); fv[c] = True
        f_rank[ii] = [(prev[~fv] > prev[j]).sum() + 1 for j in J]
    mlm["rank_ease"] = e_rank
    mlm["rank_freq"] = f_rank
    # 公平版模型名次：同样排除样本中已看到的其他种；需要完整分布，只在 A.l3a_runs 条 run 上重算
    from oralmicro_fm import analysis as AN
    if A.l3a_runs < len(S):
        sub = S.sample(A.l3a_runs, random_state=SEED)
    else:
        sub = S
    fmg = __import__("oralmicro_fm").load_pretrained()
    items, groups = [], []
    for k, r in enumerate(sub.row.to_numpy()):
        x = enc.encode(int(r)); items.append(x)
        groups += [(k, np.array([q])) for q in np.where(x["is_tax"] & C.is_species[x["id"]])[0]]
    fair = {}
    for gi, pos, lp in AN._masked_logp(fmg, items, groups, 128, "auto"):
        k = groups[gi][0]; x = items[k]
        t = int(x["id"][pos[0]]); j = tokcol[C.vocab.token.iat[t]]
        l = lp[0].copy(); v = vis[sub.run.iat[k]]
        lt = l[j]; l[v] = -np.inf
        fair[(sub.run.iat[k], C.vocab.token.iat[t])] = int((l > lt).sum()) + 1
    mlm["rank_model_fair"] = [fair.get(k, -1) for k in zip(mlm.run, mlm.token)]
    mlm["prev"] = prev[toks]
    q = np.quantile(mlm.prev, [1 / 3, 2 / 3])
    mlm["tier"] = np.where(mlm.prev < q[0], "rare", np.where(mlm.prev < q[1], "mid", "common"))

    def summ(d):
        o = {"n": len(d)}
        for m, c in (("model_allsp", "rank_pred"), ("model", "rank_model_fair"), ("ease", "rank_ease"), ("freq", "rank_freq")):
            r = d[c].to_numpy()
            o[m] = {"top1": float((r <= 1).mean()), "top10": float((r <= 10).mean()), "mrr": float((1 / r).mean())}
        return o
    F = mlm[mlm.rank_model_fair > 0]
    res = {"ease_lambda": A.ease_lam, "tier_edges_prev": q.tolist(), "fair_subset_runs": int(F.run.nunique()),
           "note": "model = visible species excluded (same rule as EASE/freq); model_allsp = rank over all species",
           "all": summ(F), **{t: summ(F[F.tier == t]) for t in ("rare", "mid", "common")}}
    mlm = F
    # 每研究：model top10 - ease top10，看是否少数研究驱动
    g = mlm.groupby(mlm.run.map(dict(zip(S.run, S.study))))
    d = g.apply(lambda x: (x.rank_model_fair <= 10).mean() - (x.rank_ease <= 10).mean())
    res["per_study_top10_model_minus_ease"] = {"studies": len(d), "median": float(d.median()),
                                               "share_model_ahead": float((d > 0).mean())}
    # 按区域
    M = meta_heldout().set_index("run")
    mlm["region"] = mlm.run.map(M.region)
    res["by_region_top10"] = {k: {"n": len(x), "model": float((x.rank_model_fair <= 10).mean()),
                                  "ease": float((x.rank_ease <= 10).mean())}
                              for k, x in mlm.groupby("region") if len(x) > 2000}
    mlm.to_parquet(Path(A.out) / "l3a_slots.parquet")
    save("l3a", res)
    print(json.dumps(res, indent=1))


# ---- l3b -----------------------------------------------------------------------------------------------

def resid(y, X):
    X1 = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X1, y, rcond=None)[0]
    return y - X1 @ b, b


def step_l3b():
    from oralmicro_fm.data import Corpus  # noqa
    fm, C, enc, sp, prev, B = train_stats()
    lp = np.log(np.maximum(prev, 1e-6))
    sets = {}
    for s in ("s16", "wgs", "s16q0"):
        p = dump_dir(s) / "runs.parquet"
        if p.exists():
            sets[s] = pd.read_parquet(p).assign(set=s)
    D = pd.concat(sets.values(), ignore_index=True)
    D = D[D.n_scored > 0].copy()
    # 对照：不用模型的典型性 = 看到的种的训练流行度对数的平均
    for s, g in D.groupby("set"):
        Cs = C if s != "wgs" else corpus("WGS_985_test")
        es = enc if s != "wgs" else __import__("oralmicro_fm.analysis", fromlist=["x"]).encoder(fm, Cs)
        _, cols = seen_species(Cs, es, g.row.to_numpy())
        D.loc[g.index, "freq_typ"] = [lp[c].mean() if len(c) else np.nan for c in cols]
    D["log_depth"] = np.log10(D.depth.clip(lower=1)); D["log_nsp"] = np.log10(D.n_species.clip(lower=1))
    ref = D.set == "s16"
    res = {"n": D.groupby("set").size().to_dict()}
    for sc in ("pll_mean", "freq_typ"):
        X = D[["log_depth", "log_nsp"]].to_numpy()
        _, b = resid(D.loc[ref, sc].to_numpy(), X[ref.to_numpy()])     # 只在 16S heldout 上拟合
        D[sc + "_res"] = D[sc] - np.column_stack([np.ones(len(X)), X]) @ b
    res["corr_with_depth"] = {sc: float(D.loc[ref, [sc, "log_depth"]].corr(method="spearman").iat[0, 1])
                              for sc in ("pll_mean", "freq_typ")}
    res["corr_with_nsp"] = {sc: float(D.loc[ref, [sc, "log_nsp"]].corr(method="spearman").iat[0, 1])
                            for sc in ("pll_mean", "freq_typ")}

    def comp(mask_a, mask_b, label):
        """a = 应该更典型；AUROC = P(a 的分数 > b 的分数)"""
        o = {"n_a": int(mask_a.sum()), "n_b": int(mask_b.sum())}
        y = np.r_[np.ones(mask_a.sum()), np.zeros(mask_b.sum())]
        for sc in ("pll_mean", "pll_mean_res", "freq_typ", "freq_typ_res", "log_depth"):
            o[sc] = auroc(y, np.r_[D.loc[mask_a, sc], D.loc[mask_b, sc]])
        res[label] = o
    comp(D.set == "s16", D.set == "wgs", "s16_vs_wgs")
    comp(D.set == "s16", D.set == "s16q0", "qc1_vs_qc0")
    # 深度匹配：qc0 深度都 < ~5.5k，只和同深度段的 qc1 比
    lo = (D.set == "s16") & (D.depth <= D.loc[D.set == "s16q0", "depth"].max())
    comp(lo, D.set == "s16q0", "qc1_vs_qc0_depth_matched")
    # 健康 vs 疾病（16S heldout；每研究内比较）
    M = meta_heldout().set_index("run")
    h = D[ref].copy()
    h = h.join(M[["status", "condition", "body_site", "study_is_human_oral"]], on="run")
    hc = h[h.status.isin(["case", "control"])]
    y = (hc.status == "control").astype(int).to_numpy()
    res["control_vs_case"] = {"n": len(hc), "studies": int(hc.study.nunique())}
    for sc in ("pll_mean", "pll_mean_res", "freq_typ_res"):
        w, k = within_auroc(y, hc[sc].to_numpy(), hc.study.to_numpy())
        res["control_vs_case"][sc] = {"pooled": auroc(y, hc[sc]), "within_study_mean": w, "n_study": k}
    for cond in ("periodontitis", "dental caries", "oral squamous cell carcinoma"):
        st = hc[hc.condition == cond].study.unique()
        x = hc[hc.study.isin(st) & hc.condition.isin([cond, "healthy"])]
        yy = (x.condition == "healthy").astype(int).to_numpy()
        w, k = within_auroc(yy, x.pll_mean_res.to_numpy(), x.study.to_numpy())
        res[f"healthy_vs_{cond}"] = {"n": len(x), "pll_res_within": w, "n_study": k,
                                     "freq_res_within": within_auroc(yy, x.freq_typ_res.to_numpy(), x.study.to_numpy())[0]}
    res["by_body_site_pll_res_median"] = h.groupby("body_site").pll_mean_res.median().round(3).to_dict()
    res["by_region_pll_res_median"] = h.groupby("region").pll_mean_res.median().round(3).to_dict()
    res["by_human_oral_pll_res_median"] = h.groupby("study_is_human_oral").pll_mean_res.median().round(3).to_dict()
    # 最不典型的研究
    st = h.groupby("study").agg(n=("run", "size"), pll_res=("pll_mean_res", "median")).query("n >= 20")
    res["least_typical_studies"] = st.nsmallest(10, "pll_res").round(3).reset_index().to_dict("records")
    D.to_parquet(Path(A.out) / "l3b_runs.parquet")
    save("l3b", res)
    print(json.dumps(res, indent=1, default=float))


# ---- l1 ------------------------------------------------------------------------------------------------

L1_TARGETS = {   # 每个种的向量能否看出它所在样本的这些属性；bin 任务只用两类都有的研究
    "site_saliva_vs_plaque": ("body_site", ["saliva"], ["dental_plaque", "subgingival_plaque", "supragingival_plaque"]),
    "perio_vs_healthy": ("condition", ["periodontitis"], ["healthy"]),
    "region_V4_vs_V3V4": ("region", ["V4"], ["V3-V4"]),
    "platform_illumina_vs_other": ("platform", ["ILLUMINA"], ["LS454", "ION_TORRENT"]),
}
L1_NAMED = ["HMT-698", "HMT-161", "HMT-619", "HMT-613", "HMT-584", "HMT-686", "HMT-666"]
L1_TOP = 30            # 出现最多的前 30 个种 + 上面的点名种
L1_CAP = 4000          # 每种最多用 4000 次出现


def grp_cv(X, y, g, kind="bin", k=5):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr
    if len(np.unique(g)) < k:
        return float("nan")
    P = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(X, y, g):
        if kind == "bin" and len(np.unique(y[tr])) < 2:
            return float("nan")
        sc = StandardScaler().fit(X[tr])
        m = (LogisticRegression(C=0.1, max_iter=2000) if kind == "bin" else Ridge(alpha=10.0)).fit(sc.transform(X[tr]), y[tr])
        P[te] = m.predict_proba(sc.transform(X[te]))[:, 1] if kind == "bin" else m.predict(sc.transform(X[te]))
    return auroc(y, P) if kind == "bin" else float(spearmanr(y, P)[0])


def sample_tokens(set_name, runs):
    """tokens.parquet 中属于这些 run 的行 + 对应 H（float32）"""
    d = dump_dir(set_name)
    T = pd.read_parquet(d / "tokens.parquet")
    T["h"] = np.arange(len(T))
    T = T[T.run.isin(set(runs))].copy()
    H = np.load(d / "H_final.f16.npy", mmap_mode="r")
    return T, np.asarray(H[T.h.to_numpy()], np.float32)


def untrained_states(rows):
    import oralmicro_fm as ofm
    from oralmicro_fm import analysis as AN
    fm0 = ofm.load_pretrained(trained=False, seed=0)
    C = corpus()
    meta, H = AN.token_states(fm0, C, rows, dtype=np.float32)
    z = ofm.embed_corpus(fm0, C, rows, pool="mean")
    return meta, H[-1], z


def step_l1():
    from joblib import Parallel, delayed
    S = pd.read_csv(Path(A.out) / "sample20k.tsv", sep="\t")
    M = meta_heldout().set_index("run")
    T, H = sample_tokens("s16", S.run)
    log("l1 tokens", len(T), H.shape)
    cache = Path(A.out) / "l1_untrained.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); m0 = pd.DataFrame({"run": z["run"], "token": z["token"]}); H0 = z["H"]; Z0 = z["Z"]
    else:
        m0, H0, Z0 = untrained_states(S.row.to_numpy())
        np.savez(cache, run=m0.run.to_numpy(), token=m0.token.to_numpy(), H=H0.astype(np.float16), Z=Z0)
    H0 = np.asarray(H0, np.float32)
    assert (m0.run.to_numpy() == T.run.to_numpy()).all() and (m0.token.to_numpy() == T.token.to_numpy()).all()
    zs = np.load(dump_dir("s16") / "z_mean.npy", mmap_mode="r")
    runs16 = pd.read_parquet(dump_dir("s16") / "runs.parquet", columns=["run"]).run
    zi = dict(zip(runs16, range(len(runs16))))
    T = T.join(M[["study", "body_site", "condition", "region", "platform", "depth"]], on="run")
    T["log_rel"] = np.log10(T.rel.clip(lower=1e-6)); T["log_rank"] = np.log10(T["rank"])
    sp = T[T.kind == "species"]
    occ = sp.token.value_counts()
    toks = [t for t in occ.index[:L1_TOP]] + [t for t in L1_NAMED if t in occ.index and occ[t] >= MIN_OCC and t not in occ.index[:L1_TOP]]

    # 1a 方差分解（全部出现 ≥ MIN_OCC 的种）
    def vardec(Hm, idx_by_tok):
        within = total = 0.0
        mu_all = Hm[np.concatenate(list(idx_by_tok.values()))].mean(0)
        for ii in idx_by_tok.values():
            X = Hm[ii]; mu = X.mean(0)
            within += ((X - mu) ** 2).sum(); total += ((X - mu_all) ** 2).sum()
        return within / total
    pos = np.arange(len(T))
    keep = {t: pos[(T.token == t).to_numpy()] for t in occ.index[occ >= MIN_OCC]}
    res = {"tokens": len(T), "runs": int(T.run.nunique()), "species_ge_min_occ": len(keep),
           "vardec_within_share": {"trained": vardec(H, keep), "untrained": vardec(H0, keep), "static": 0.0}}
    # 种内变化有多少是自身丰度/名次解释的（线性 R2，各种平均）
    r2 = []
    for t, ii in keep.items():
        X = T.iloc[ii][["log_rel", "log_rank"]].to_numpy()
        Y = H[ii] - H[ii].mean(0)
        X1 = np.column_stack([np.ones(len(X)), X])
        Bc = np.linalg.lstsq(X1, Y, rcond=None)[0]
        r2.append(1 - ((Y - X1 @ Bc) ** 2).sum() / (Y ** 2).sum())
    res["within_r2_by_own_abundance_median"] = float(np.median(r2))
    log("l1 vardec done")

    # 1b 每种内探针
    def one(t):
        ii = keep[t]
        if len(ii) > L1_CAP:
            ii = np.random.default_rng(SEED).choice(ii, L1_CAP, replace=False)
        d = T.iloc[ii]
        g = d.study.to_numpy()
        feats = {"trained": H[ii], "untrained": H0[ii], "own_abund": d[["log_rel", "log_rank"]].to_numpy(),
                 "sample_vec": np.asarray(zs[[zi[r] for r in d.run]], np.float32)}
        o = {"token": t, "name": d.name.iat[0], "n": len(ii), "studies": int(len(np.unique(g)))}
        for lab, (col, pos_v, neg_v) in L1_TARGETS.items():
            m = d[col].isin(pos_v + neg_v).to_numpy()
            st = pd.Series(d[col].isin(pos_v).to_numpy()[m]).groupby(g[m]).agg(["min", "max"])
            mixed = set(st.index[st["min"] != st["max"]])
            if lab.startswith(("perio", "site")):
                m = m & np.isin(g, list(mixed))       # 只用研究内两类都有的研究，避免"认研究"
            y = d[col].isin(pos_v).to_numpy()[m].astype(int)
            if m.sum() < 100 or min(np.bincount(y, minlength=2)) < 30:
                continue
            o[lab] = {"n": int(m.sum()), **{f: grp_cv(X[m], y, g[m]) for f, X in feats.items()}}
        yd = np.log10(d.depth.clip(lower=1)).to_numpy()
        o["log_depth_spearman"] = {f: grp_cv(X, yd, g, "reg") for f, X in feats.items()}
        return o
    per = Parallel(n_jobs=12)(delayed(one)(t) for t in toks)
    res["per_species"] = per
    summ = {}
    for lab in list(L1_TARGETS) + ["log_depth_spearman"]:
        rows = [p[lab] for p in per if lab in p]
        if rows:
            summ[lab] = {"n_species": len(rows), **{f: float(np.nanmedian([r[f] for r in rows]))
                                                     for f in ("trained", "untrained", "own_abund", "sample_vec")}}
    res["probe_median_over_species"] = summ

    # 1c 点名种：健康唾液 vs 牙周炎龈下菌斑，组内 / 组间余弦
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
    ex = {}
    for t in L1_NAMED:
        d = T[(T.token == t)]
        a = d[(d.condition == "healthy") & (d.body_site == "saliva")]
        b = d[(d.condition == "periodontitis") & (d.body_site == "subgingival_plaque")]
        if len(a) < 20 or len(b) < 20:
            ex[t] = {"name": d.name.iat[0] if len(d) else t, "n_a": len(a), "n_b": len(b)}; continue
        rng = np.random.default_rng(SEED)
        A_ = Hn[pos[T.index.get_indexer(rng.choice(a.index, min(300, len(a)), replace=False))]]
        B_ = Hn[pos[T.index.get_indexer(rng.choice(b.index, min(300, len(b)), replace=False))]]
        ex[t] = {"name": d.name.iat[0], "n_a": len(a), "n_b": len(b),
                 "cos_within_healthy_saliva": float((A_ @ A_.T)[np.triu_indices(len(A_), 1)].mean()),
                 "cos_within_perio_subg": float((B_ @ B_.T)[np.triu_indices(len(B_), 1)].mean()),
                 "cos_between": float((A_ @ B_.T).mean()),
                 "studies_a": int(a.study.nunique()), "studies_b": int(b.study.nunique())}
    res["named_examples"] = ex
    save("l1", res)
    print(json.dumps({k: v for k, v in res.items() if k != "per_species"}, indent=1, default=float))


# ---- l2 ------------------------------------------------------------------------------------------------

def clr_matrix(C, rows, min_prev=0.001):
    """CLR of the raw corpus tokens (species + genus|unresolved, no region folding); prevalence over these rows"""
    from oralmicro_fm.baselines import clr
    tax = np.where(C.is_taxon)[0]
    col = -np.ones(C.V, np.int64); col[tax] = np.arange(len(tax))
    X = np.zeros((len(rows), len(tax)), np.float32)
    for i, r in enumerate(rows):
        t, c = C.run_tokens(int(r))
        np.add.at(X[i], col[t.astype(np.int64)], c)
    return clr(X, min_prev).astype(np.float32)


def l2_tasks(D):
    """heldout 内的二分类任务；只用两类都有的研究（研究内对比）"""
    T = {}
    def mk(lab, mask, ypos):
        d = D[mask]
        y = ypos[mask].astype(int)
        mixed = y.groupby(d.study).agg(["min", "max"]); mixed = mixed.index[mixed["min"] != mixed["max"]]
        m = d.study.isin(mixed)
        T[lab] = (d.index[m].to_numpy(), y[m].to_numpy(), d.study[m].to_numpy())
    cond = D.condition.fillna("")
    for c in ("periodontitis", "dental caries", "oral squamous cell carcinoma", "gingivitis"):
        mk(f"{c}_vs_healthy", cond.isin([c, "healthy"]), (cond == c).rename("y"))
    bs = D.body_site.fillna("")
    mk("saliva_vs_plaque", bs.isin(["saliva", "dental_plaque", "subgingival_plaque", "supragingival_plaque"]),
       (bs == "saliva").rename("y"))
    mk("subg_vs_supra", bs.isin(["subgingival_plaque", "supragingival_plaque"]), (bs == "subgingival_plaque").rename("y"))
    mk("tongue_vs_saliva", bs.isin(["tongue", "saliva"]), (bs == "tongue").rename("y"))
    sx = D.host_sex.fillna("")
    mk("sex", sx.isin(["female", "male"]), (sx == "female").rename("y"))
    ag = D.age_group.fillna("")
    mk("child_vs_adult", ag.isin(["child", "adult"]), (ag == "child").rename("y"))
    return T


def pair_sims(Z, i, j):
    a, b = Z[i], Z[j]
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def step_l2():
    C = corpus()
    run = pd.read_parquet(dump_dir("s16") / "runs.parquet", columns=["run", "row"])
    M = meta_heldout().set_index("run")
    D = run.join(M.drop(columns=["row"]), on="run").reset_index(drop=True)
    Z = np.asarray(np.load(dump_dir("s16") / "z_mean.npy"), np.float32)
    Zc = np.asarray(np.load(dump_dir("s16") / "z_cls.npy"), np.float32)
    cache = Path(A.out) / "l2_clr.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        X = clr_matrix(C, D.row.to_numpy()); np.save(cache, X)
    log("l2 clr", X.shape)
    res = {"n": len(D)}
    # 2a / 2d 探针
    from joblib import Parallel, delayed
    T = l2_tasks(D)
    tech = {"V4_vs_V3V4": (D.region.isin(["V4", "V3-V4"]), D.region == "V4"),
            "V1V2_vs_V4": (D.region.isin(["V1-V2", "V4"]), D.region == "V1-V2"),
            "illumina_vs_454": (D.platform.isin(["ILLUMINA", "LS454"]), D.platform == "ILLUMINA")}
    for k, (m, y) in tech.items():
        T["tech_" + k] = (D.index[m].to_numpy(), y[m].astype(int).to_numpy(), D.study[m].to_numpy())
    rng = np.random.default_rng(SEED)
    jobs = []
    for lab, (ii, y, g) in T.items():
        if len(np.unique(g)) < 5:
            continue
        if len(ii) > 15000:
            k = rng.choice(len(ii), 15000, replace=False); ii, y, g = ii[k], y[k], g[k]
        for f, F in (("fm_mean", Z), ("fm_cls", Zc), ("clr", X)):
            jobs.append((lab, f, ii, y, g, F))
    out = Parallel(n_jobs=12)(delayed(lambda a: (a[0], a[1], grp_cv(a[5][a[2]], a[3], a[4])))(j) for j in jobs)
    pr = {}
    for lab, f, v in out:
        ii, y, g = T[lab]
        pr.setdefault(lab, {"n": len(ii), "studies": int(len(np.unique(g))), "pos": int(y.sum())})[f] = v
    res["probes_grp5"] = pr
    log("l2 probes done")
    # 2b 同人 vs 不同人；2c 同一 sample 多 run
    D["subj"] = np.where(D.subject_id.fillna("") != "", D.study + "|" + D.subject_id.fillna(""), "")
    D["site"] = D.body_site.fillna("")
    same_s, same_p, diff_p = [], [], []
    for (st, site), g in D[(D.site != "")].groupby(["study", "site"]):
        if len(g) < 4:
            continue
        for s, gg in g[g.subj != ""].groupby("subj"):
            ii = gg.index.to_numpy(); sa = gg.sample_accession.to_numpy()
            for a in range(len(ii)):
                for b in range(a + 1, len(ii)):
                    (same_s if sa[a] == sa[b] else same_p).append((ii[a], ii[b]))
        # 不同人：同研究同部位随机配对，数量与同人对相当
        has = g[g.subj != ""]
        if has.subj.nunique() >= 2:
            k = min(200, len(has) * 2)
            a = rng.choice(has.index.to_numpy(), k); b = rng.choice(has.index.to_numpy(), k)
            ok = has.subj.reindex(a).to_numpy() != has.subj.reindex(b).to_numpy()
            diff_p += list(zip(a[ok], b[ok]))
    # 同一 sample 的多个 run：不要求 subject_id
    same_s = []
    for sa, gg in D[D.sample_accession.fillna("") != ""].groupby("sample_accession"):
        ii = gg.index.to_numpy()
        same_s += [(ii[a], ii[b]) for a in range(len(ii)) for b in range(a + 1, len(ii))]
    same_p, diff_p, same_s = map(np.array, (same_p, diff_p, same_s))
    # 只保留两类都有的研究
    st_of = D.study.to_numpy()
    both = set(st_of[same_p[:, 0]]) & set(st_of[diff_p[:, 0]]) if len(same_p) and len(diff_p) else set()
    same_p = same_p[np.isin(st_of[same_p[:, 0]], list(both))]; diff_p = diff_p[np.isin(st_of[diff_p[:, 0]], list(both))]
    if len(same_p) > 200000:
        same_p = same_p[rng.choice(len(same_p), 200000, replace=False)]
    sub = {"same_subject_pairs": len(same_p), "diff_subject_pairs": len(diff_p), "studies": len(both)}
    y = np.r_[np.ones(len(same_p)), np.zeros(len(diff_p))]
    P = np.r_[same_p, diff_p] if len(same_p) else np.zeros((0, 2), int)
    for f, F, sim in (("fm_mean_cos", Z, "cos"), ("fm_cls_cos", Zc, "cos"), ("clr_neg_euclid", X, "euc"), ("clr_cos", X, "cos")):
        s = pair_sims(F, P[:, 0], P[:, 1]) if sim == "cos" else -np.linalg.norm(F[P[:, 0]] - F[P[:, 1]], axis=1)
        w, k = within_auroc(y.astype(int), s, st_of[P[:, 0]], min_n=20)
        sub[f] = {"pooled": auroc(y, s), "within_study_mean": w, "n_study": k}
    res["same_subject"] = sub
    # 2c 同一 sample 的多个 run：相对同人不同 sample 的对
    reg = D.region.to_numpy()
    rep = {"pairs": len(same_s)}
    if len(same_s):
        rep["same_region_share"] = float((reg[same_s[:, 0]] == reg[same_s[:, 1]]).mean())
        rep["studies"] = int(len(set(st_of[same_s[:, 0]])))
        for f, F in (("fm_mean", Z), ("clr", X)):
            s_rep = pair_sims(F, same_s[:, 0], same_s[:, 1])
            s_sub = pair_sims(F, same_p[:, 0], same_p[:, 1]) if len(same_p) else np.array([np.nan])
            s_dif = pair_sims(F, diff_p[:, 0], diff_p[:, 1])
            rep[f] = {"median_cos_rep": float(np.median(s_rep)), "median_cos_same_subject": float(np.nanmedian(s_sub)),
                      "median_cos_diff_subject": float(np.median(s_dif)),
                      "auroc_rep_vs_diff_subject": auroc(np.r_[np.ones(len(s_rep)), np.zeros(len(s_dif))], np.r_[s_rep, s_dif])}
            sr = reg[same_s[:, 0]] == reg[same_s[:, 1]]
            rep[f]["median_cos_rep_same_region"] = float(np.median(s_rep[sr])) if sr.any() else None
            rep[f]["median_cos_rep_diff_region"] = float(np.median(s_rep[~sr])) if (~sr).any() else None
    res["same_sample_reruns"] = rep
    save("l2", res)
    print(json.dumps(res, indent=1, default=float))


# ---- l3c -----------------------------------------------------------------------------------------------

# 看结果前固定（12-01，凭记忆列出，正式使用前需对照文献）：(目标属, 伙伴属, 依据)
L3C_PAIRS = [
    ("Streptococcus", "Veillonella", "Veillonella 以链球菌产的乳酸为碳源"),
    ("Streptococcus", "Corynebacterium", "菌斑 hedgehog 结构：Corynebacterium 丝外周是 Streptococcus（Mark Welch 2016）"),
    ("Porphyromonas", "Treponema", "P. gingivalis 与 T. denticola 互养、共聚"),
    ("Porphyromonas", "Fusobacterium", "F. nucleatum 作为桥接菌与 P. gingivalis 共聚"),
]
L3C_SHARE = 0.01        # 插入的遮住位占样本 1 % reads
L3C_MAX = 1500          # 每对最多用的样本数


def genus_tokens(C, g):
    gid = C.id.get(f"{g}|unresolved")
    return [int(i) for i in np.where((C.to_genus == gid) & C.is_taxon)[0]] if gid is not None else []


def step_l3c():
    import oralmicro_fm as ofm
    from oralmicro_fm import analysis as AN
    fm = ofm.load_pretrained()
    C = corpus()
    enc = AN.encoder(fm, C)
    S = pd.read_csv(Path(A.out) / "sample20k.tsv", sep="\t")
    rows = S.row.to_numpy()
    seen = [set((lambda x: x["id"][x["is_tax"]])(enc.encode(int(r))).tolist()) for r in rows]
    gen_of = C.to_genus
    sp_tok = C.vocab.token.to_numpy()[np.where(C.is_species)[0]]
    rng = np.random.default_rng(SEED)
    res = {"share": L3C_SHARE, "pairs": []}
    for tg, pg, why in L3C_PAIRS:
        T_ids, P_ids = set(genus_tokens(C, tg)), set(genus_tokens(C, pg))
        T_sp = [C.vocab.token.iat[i] for i in T_ids if C.is_species[i]]
        T_col = np.isin(sp_tok, T_sp)
        ins = max(T_sp, key=lambda t: C.vocab.set_index("token").n_runs[t])     # 插入位用最常见的目标种（身份被遮住）
        cand = [k for k, s in enumerate(seen) if not (s & T_ids) and (s & P_ids)]
        if len(cand) > L3C_MAX:
            cand = list(rng.choice(cand, L3C_MAX, replace=False))
        if len(cand) < 30:
            res["pairs"].append({"target": tg, "partner": pg, "n": len(cand)}); continue
        # 对照属：该样本中相对丰度与伙伴属最接近的另一个属（不是目标、不是伙伴）
        edits_by = {}
        for k in cand:
            d = AN._counts(C, int(rows[k]))
            ga = {}
            for t, c in d.items():
                ga[gen_of[t]] = ga.get(gen_of[t], 0) + c
            pgid = C.id[f"{pg}|unresolved"]; tgid = C.id[f"{tg}|unresolved"]
            others = [g for g in ga if g not in (pgid, tgid) and g > 0]
            if not others:
                continue
            cg = min(others, key=lambda g: abs(np.log(ga[g]) - np.log(ga[pgid])))
            cname = C.vocab.token.iat[cg].split("|")[0]
            edits_by[k] = cname
        ks = list(edits_by)
        # 每个样本 3 个副本：原样+插入，删伙伴+插入，删对照+插入
        per = []
        for k in ks:
            Cv = AN.variants(C, [int(rows[k])], [{"add_rel": {ins: L3C_SHARE}, "name": "ins"},
                                                 {"drop_genus": pg, "add_rel": {ins: L3C_SHARE}, "name": "noP"},
                                                 {"drop_genus": edits_by[k], "add_rel": {ins: L3C_SHARE}, "name": "noC"}])
            per.append(Cv)
        # 合并所有 variants 为一个 corpus 再一次 fill_mask
        from oralmicro_fm.data import Corpus
        runs, toks, cnts = [], [], []
        for Cv in per:
            for i in range(1, 4):
                t, c = Cv.run_tokens(i); toks.append(t); cnts.append(c)
                x = Cv.runs.iloc[i].to_dict(); x["row"] = len(runs); runs.append(x)
        off = np.concatenate([[0], np.cumsum([len(t) for t in toks])]).astype(np.int64)
        rv = pd.DataFrame([(reg, C.vocab.token.iloc[i]) for reg, m in C.resolvable.items() for i in np.where(m)[0]],
                          columns=["region", "token"])
        Cm = Corpus.from_arrays(C.vocab, pd.DataFrame(runs), off, np.concatenate(toks), np.concatenate(cnts), rv)
        meta, LP = AN.fill_mask(fm, Cm, None, [ins])
        lpT = np.logaddexp.reduce(LP.to_numpy()[:, T_col], axis=1)
        v = pd.DataFrame({"row": meta.row, "lpT": lpT}).set_index("row").lpT.reindex(range(len(runs)))
        a = v.to_numpy().reshape(-1, 3)
        ok = np.isfinite(a).all(1)
        a = a[ok]
        dP, dC = a[:, 0] - a[:, 1], a[:, 0] - a[:, 2]        # 删掉后目标属概率下降量（log）
        o = {"target": tg, "partner": pg, "why": why, "n": int(ok.sum()), "inserted_token": ins,
             "lp_target_mean": float(a[:, 0].mean()),
             "drop_partner_mean": float(dP.mean()), "drop_control_mean": float(dC.mean()),
             "share_partner_gt_control": float((dP > dC).mean())}
        from scipy.stats import wilcoxon
        o["wilcoxon_p"] = float(wilcoxon(dP, dC).pvalue)
        # 同一批样本：伙伴属丰度 vs 目标属概率（样本间）
        prel = []
        for k in np.array(ks)[ok]:
            d = AN._counts(C, int(rows[k])); tot = sum(d.values())
            prel.append(sum(c for t, c in d.items() if t in P_ids) / tot)
        from scipy.stats import spearmanr
        o["spearman_partner_abund_vs_lpT"] = float(spearmanr(np.log10(prel), a[:, 0])[0])
        res["pairs"].append(o)
        log("l3c", tg, pg, o["n"], round(o["share_partner_gt_control"], 3))
    save("l3c", res)
    print(json.dumps(res, indent=1, ensure_ascii=False))


# ---- l1d -----------------------------------------------------------------------------------------------

def read_strat_paths(run):
    p = FUNC / "per_run" / run / "pathabundance.tsv"
    if not p.exists():
        return None
    d = {}
    for line in open(p):
        if line.startswith("#") or "|" not in line or line.startswith(("UNMAPPED", "UNINTEGRATED")):
            continue
        k, v = line.rstrip("\n").split("\t")
        pw, tax = k.split("|", 1)
        if ".s__" not in tax:
            continue
        sp = tax.split(".s__")[1].replace("_", " ")
        d.setdefault(sp, {})[pw] = float(v)
    return d


def step_l1d():
    from scipy.stats import spearmanr
    F = pd.read_csv(FUNC / "tables" / "runs.tsv", sep="\t")
    W = pd.read_parquet(dump_dir("wgs") / "runs.parquet")
    runs = [r for r in F.run if r in set(W.run)]
    strat = {r: read_strat_paths(r) for r in runs}
    strat = {r: d for r, d in strat.items() if d}
    T, H = sample_tokens("wgs", list(strat))
    T = T.reset_index(drop=True)
    import oralmicro_fm as ofm
    from oralmicro_fm import analysis as AN
    Cw = corpus("WGS_985_test")
    rows_w = Cw.runs.set_index("run").row.reindex(T.run.drop_duplicates()).to_numpy()
    m0, H0 = AN.token_states(ofm.load_pretrained(trained=False, seed=0), Cw, rows_w)
    assert (m0.run.to_numpy() == T.run.to_numpy()).all() and (m0.token.to_numpy() == T.token.to_numpy()).all()
    H0 = H0[-1]
    zw = np.asarray(np.load(dump_dir("wgs") / "z_mean.npy"), np.float32)
    zi = dict(zip(W.run, range(len(W))))
    dep = dict(zip(F.run, np.log10(F.reads_to_humann.clip(lower=1))))
    st = dict(zip(F.run, F.study))
    res = {"runs_with_stratified": len(strat), "species": []}
    rng = np.random.default_rng(SEED)
    for name, g in T[T.kind == "species"].groupby("name"):
        rr = [r for r in g.run if name in strat.get(r, {})]
        if len(rr) < 50:
            continue
        g = g[g.run.isin(rr)].drop_duplicates("run")
        pw = sorted(set().union(*[strat[r][name] for r in g.run]))
        P = np.array([[strat[r][name].get(p, 0) for p in pw] for r in g.run])
        nP = np.log10((P > 0).sum(1) + 1)                                         # 检出通路数（检测深度的代理）
        P = np.log1p(P / np.maximum(P.sum(1, keepdims=True), 1e-12) * 1e4)      # 种内通路组成（不含丰度）
        Hs = H[g.index.to_numpy()]
        n = len(g)
        i, j = np.triu_indices(n, 1)
        if len(i) > 50000:
            k = rng.choice(len(i), 50000, replace=False); i, j = i[k], j[k]
        cos = lambda X: 1 - (X[i] * X[j]).sum(1) / np.maximum(np.linalg.norm(X[i], axis=1) * np.linalg.norm(X[j], axis=1), 1e-12)
        dH, dP = cos(Hs), cos(P)
        dH0 = cos(H0[g.index.to_numpy()])
        Zs = zw[[zi[r] for r in g.run]]; dZ = cos(Zs)
        la = np.log10(g.rel.clip(lower=1e-6)).to_numpy(); dA = np.abs(la[i] - la[j])
        dd = np.array([dep[r] for r in g.run]); dD = np.abs(dd[i] - dd[j])
        sameS = np.array([st[r] for r in g.run]); sS = (sameS[i] == sameS[j]).astype(float)
        # 偏相关：dH 和 dP 各对 (dZ, dA, dD, 同研究) 回归后的残差
        dN = np.abs(nP[i] - nP[j])
        Xc = np.column_stack([dZ, dA, dD, sS])
        Xn = np.column_stack([dZ, dA, dD, sS, dN, nP[i] + nP[j]])
        o_n = (spearmanr(resid(dH, Xn)[0], resid(dP, Xn)[0])[0], spearmanr(resid(dH0, Xn)[0], resid(dP, Xn)[0])[0])
        rH, _ = resid(dH, Xc); rP, _ = resid(dP, Xc); rH0, _ = resid(dH0, Xc)
        o = {"name": name, "runs": n, "pathways": len(pw), "studies": int(len(set(sameS))),
             "spearman_dH_dP": float(spearmanr(dH, dP)[0]), "spearman_dZ_dP": float(spearmanr(dZ, dP)[0]),
             "spearman_dA_dP": float(spearmanr(dA, dP)[0]), "spearman_dD_dP": float(spearmanr(dD, dP)[0]),
             "partial_dH_dP": float(spearmanr(rH, rP)[0]), "partial_untrained": float(spearmanr(rH0, rP)[0]),
             "spearman_dN_dP": float(spearmanr(dN, dP)[0]), "spearman_dN_dH": float(spearmanr(dN, dH)[0]),
             "partial_ctrl_detect": float(o_n[0]), "partial_ctrl_detect_untrained": float(o_n[1])}
        # 只看同研究内的对
        m = sS == 1
        if m.sum() > 200:
            rH2, _ = resid(dH[m], Xc[m][:, :3]); rP2, _ = resid(dP[m], Xc[m][:, :3])
            o["partial_dH_dP_within_study"] = float(spearmanr(rH2, rP2)[0])
        res["species"].append(o)
    sp = pd.DataFrame(res["species"])
    if len(sp):
        from scipy.stats import wilcoxon
        res["summary"] = {"n_species": len(sp), **{c: float(sp[c].median()) for c in sp.columns if c.startswith(("spearman", "partial"))},
                          "share_partial_pos": float((sp.partial_dH_dP > 0).mean()),
                          "share_trained_gt_untrained": float((sp.partial_dH_dP > sp.partial_untrained).mean()),
                          "wilcoxon_trained_vs_untrained_p": float(wilcoxon(sp.partial_dH_dP, sp.partial_untrained).pvalue),
                          "wilcoxon_partial_p": float(wilcoxon(sp.partial_dH_dP).pvalue) if len(sp) >= 6 else None}
    save("l1d", res)
    print(json.dumps(res.get("summary"), indent=1))
    print(sp.sort_values("partial_dH_dP").to_string() if len(sp) else "no species")


# ---- inv4 ----------------------------------------------------------------------------------------------

INV_KEYS = ["mouthwash", "chlorhex", "metronid", "antibiot", "amoxic", "scaling", "root planing", "periodontal treatment",
            "probiotic", "fluorid", "treatment", "therapy", "intervention", "xylitol", "arginine", "toothpaste"]


def step_inv4():
    r = pd.read_csv(CORPUS / "16S_subj_v1" / "runs.tsv", sep="\t")
    m = pd.read_parquet(BENCH_DATA / "run_meta_joined.parquet").drop(columns=["study"])
    D = r[r.qc == 1].merge(m, on="run", how="left")
    txt = (D.study_exposures.fillna("") + " " + D.study_diseases.fillna("") + " " + D.study_population.fillna("")).str.lower()
    hit = pd.Series(False, index=D.index)
    for k in INV_KEYS:
        hit |= txt.str.contains(k)
    hit |= D.condition.fillna("").str.contains("treatment|post-|surgery", case=False)
    X = D[hit].copy()
    X["subj"] = X.subject_id.fillna("")
    X["tp"] = X.timepoint_raw.fillna("")
    rows = []
    for st, g in X.groupby("study"):
        gs = g[g.subj != ""]
        multi = gs.groupby("subj").tp.nunique()
        rows.append({"study": st, "runs": len(g), "heldout": int((g.split == "heldout").sum()),
                     "train": int((g.split == "train").sum()), "subjects": int(gs.subj.nunique()),
                     "subjects_ge2_timepoints": int((multi >= 2).sum()),
                     "heldout_subjects_ge2_timepoints": int((gs[gs.split == "heldout"].groupby("subj").tp.nunique() >= 2).sum()),
                     "timepoints": "; ".join(map(str, g.tp.replace("", np.nan).dropna().value_counts().index[:6])),
                     "exposures": g.study_exposures.iat[0], "diseases": g.study_diseases.iat[0],
                     "body_site": "; ".join(g.body_site.fillna("").value_counts().index[:3])})
    T = pd.DataFrame(rows).sort_values("heldout_subjects_ge2_timepoints", ascending=False)
    T.to_csv(Path(A.out) / "inv4_studies.tsv", sep="\t", index=False)
    save("inv4", {"studies": len(T), "studies_ge10_paired_subjects": int((T.subjects_ge2_timepoints >= 10).sum()),
                  "studies_ge10_heldout_paired_subjects": int((T.heldout_subjects_ge2_timepoints >= 10).sum()),
                  "heldout_paired_subjects": int(T.heldout_subjects_ge2_timepoints.sum()), "heldout_runs": int(T.heldout.sum())})
    print(T[["study", "runs", "heldout", "subjects_ge2_timepoints", "heldout_subjects_ge2_timepoints", "timepoints", "exposures"]]
          .head(30).to_string(max_colwidth=70))


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--dump", default="/mnt/data/oralfm/interp/heldout_v1")
    ap.add_argument("--out", default=str(ROOT / "runs_paper" / "interp"))
    ap.add_argument("--ease-lam", dest="ease_lam", type=float, default=500.0)
    ap.add_argument("--l3a-runs", dest="l3a_runs", type=int, default=3000)
    A = ap.parse_args()
    Path(A.out).mkdir(parents=True, exist_ok=True)
    globals()["step_" + A.step]()


if __name__ == "__main__":
    main()

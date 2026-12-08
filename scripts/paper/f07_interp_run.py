"""图 6（模型没见过疾病标签，学到的菌间关系和已知牙周生物学对不对得上）的计算脚本。不训练任何模型。

算法和试跑脚本 x_interp_rehearsal.py / x_interp_rehearsal2.py 完全一样（直接调用它们的函数），这里只是把图要用的
全部数字和向量存下来。

usage (LAN, env fm-bench):
  python scripts/paper/f06_interp_run.py [--device cuda]
写 runs_paper/f06/f06_interp_results.json（全部数字）和 f06_interp_arrays.npz（每个菌的升幅、矩阵）。
然后把这两个文件拷到本机同一路径，跑 python3 scripts/paper/f06_interp_plot.py。
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_interp_rehearsal as R  # noqa: E402
import x_interp_rehearsal2 as R2  # noqa: E402
import x_interp_knockout as KO  # noqa: E402
from x_interp_rehearsal import auc  # noqa: E402
from paperlib import collate  # noqa: E402

GRID = HERE / "f06_interp_grid.json"
G = json.load(open(GRID))
OUT = R.ROOT / G["out"]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


@torch.no_grad()
def forward_embed_and_tokens(cx, model, xs, target_toks, bs=64):
    """Forward pass over encoded samples: returns mean-pooled sample embeddings Z [N, D]
    and per-target-taxon contextual hidden states h[pos] for samples where that taxon is present."""
    dev = cx.dev
    Z_parts = []
    tok_idx = {int(t): [] for t in target_toks}
    tok_vec = {int(t): [] for t in target_toks}
    tset = set(tok_idx.keys())
    for s in range(0, len(xs), bs):
        batch_xs = xs[s:s + bs]
        b = {k_: v.to(dev) for k_, v in collate(batch_xs).items()}
        h = model(b)
        z = model.pool(h, b)["mean"].float().cpu().numpy()
        Z_parts.append(z)
        h_np = h.float().cpu().numpy()
        for bi, x in enumerate(batch_xs):
            ids = x["id"]
            for pos, tid in enumerate(ids):
                tid_i = int(tid)
                if tid_i in tset:
                    tok_idx[tid_i].append(s + bi)
                    tok_vec[tid_i].append(h_np[bi, pos])
    Z = np.concatenate(Z_parts, axis=0).astype(np.float32)
    tok_out = {}
    for t in tok_idx:
        if tok_idx[t]:
            tok_out[t] = (np.array(tok_idx[t], dtype=np.int64), np.stack(tok_vec[t], axis=0).astype(np.float32))
        else:
            tok_out[t] = (np.array([], dtype=np.int64), np.zeros((0, Z.shape[1]), dtype=np.float32))
    return Z, tok_out


@torch.no_grad()
def forward_embed_only(cx, model, xs, bs=64):
    """Forward pass returning mean-pooled sample embeddings Z [N, D]."""
    dev = cx.dev
    Z_parts = []
    for s in range(0, len(xs), bs):
        b = {k_: v.to(dev) for k_, v in collate(xs[s:s + bs]).items()}
        h = model(b)
        Z_parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(Z_parts, axis=0).astype(np.float32)


def cv_auroc_5fold(X, y, studies, n_splits=5, C=0.01):
    """5-fold study-grouped StratifiedGroupKFold (StandardScaler + LogisticRegression)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.int64)
    studies = np.asarray(studies)
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_aucs = []
    for tr, te in sgkf.split(X, y, studies):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(Xtr, y[tr])
        p = clf.predict_proba(Xte)[:, 1]
        oof[te] = p
        if len(np.unique(y[te])) == 2:
            fold_aucs.append(float(roc_auc_score(y[te], p)))
    return float(roc_auc_score(y, oof)), fold_aucs


def boot_ci_mean(x, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def run_fg(cx, P, H, models, t0):
    """Compute Panel f (Output 2: single-taxon 512-d contextual embedding) and
    Panel g (Output 3: sample-level 512-d embedding shift, strictly LOSO)."""
    rows_P = [int(r) for r in P.row]
    row_to_idx = {r: i for i, r in enumerate(rows_P)}
    y_all = P.y.to_numpy().astype(np.int64)
    st_all = P.study.to_numpy()
    xs_P = [cx.encode(r, cx.cnts[r]) for r in rows_P]
    print(f"fg encoded {len(xs_P)} plaque samples ({time.time() - t0:.1f}s)", flush=True)

    f_species = G["f"]["species"]
    f_toks = [cx.mk_main[sp] for sp in f_species]
    n_splits = int(G["f"]["n_splits"])
    C_reg = float(G["f"]["C"])

    Z_by_m = {}
    tok_by_m = {}
    sample_cv = {}
    for mk, m in models:
        Z, tv = forward_embed_and_tokens(cx, m, xs_P, f_toks)
        Z_by_m[mk] = Z
        tok_by_m[mk] = tv
        oof_auc, fold_aucs = cv_auroc_5fold(Z, y_all, st_all, n_splits=n_splits, C=C_reg)
        sample_cv[mk] = {"auroc": oof_auc, "fold_aurocs": fold_aucs}
        print(f"fg [{mk}] sample-level 512-d perio CV AUROC = {oof_auc:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # Panel f: per-species 512-d contextual embedding vs untrained vs matched 5-fold CV on 1D relative abundance
    f_rows = []
    for sp, tok in zip(f_species, f_toks):
        idx_fm, V_fm = tok_by_m["oralfm"][tok]
        idx_un, V_un = tok_by_m["untrained"][tok]
        assert np.array_equal(idx_fm, idx_un), f"token index mismatch for {sp}"
        y_sp = y_all[idx_fm]
        st_sp = st_all[idx_fm]
        # Relative abundance of this species in each of these exact samples
        ab = np.array([cx.cnts[rows_P[i]][tok] / sum(cx.cnts[rows_P[i]].values()) for i in idx_fm], dtype=np.float64)
        auc_fm, _ = cv_auroc_5fold(V_fm, y_sp, st_sp, n_splits=n_splits, C=C_reg)
        auc_un, _ = cv_auroc_5fold(V_un, y_sp, st_sp, n_splits=n_splits, C=C_reg)
        auc_ab_cv, _ = cv_auroc_5fold(ab, y_sp, st_sp, n_splits=n_splits, C=C_reg)
        auc_ab_raw = float(roc_auc_score(y_sp, ab))
        auc_samp_fm, _ = cv_auroc_5fold(Z_by_m["oralfm"][idx_fm], y_sp, st_sp, n_splits=n_splits, C=C_reg)
        row_info = {
            "species": sp,
            "token": int(tok),
            "role": str(cx.role_of[tok]),
            "group": str(cx.grp_of[tok]),
            "n_healthy": int((y_sp == 0).sum()),
            "n_perio": int((y_sp == 1).sum()),
            "n_studies": int(len(np.unique(st_sp))),
            "oralfm": auc_fm,
            "untrained": auc_un,
            "abund_cv": auc_ab_cv,
            "abund_raw": auc_ab_raw,
            "sample_oralfm": auc_samp_fm,
        }
        f_rows.append(row_info)
        print(f"f {sp:26s} n={row_info['n_healthy']}/{row_info['n_perio']}  "
              f"FM={auc_fm:.3f}  Unt={auc_un:.3f}  AbCV={auc_ab_cv:.3f}  AbRaw={auc_ab_raw:.3f}", flush=True)

    res_f = {"sample_level_cv": sample_cv, "species": f_rows}

    # Panel g: sample-level 512-d embedding shift upon inserting 1 species into healthy plaque (strictly LOSO u_perio)
    n_boot = int(G["g"]["n_boot"])
    res_g = {}
    arr_fg = {}
    uniq_studies = np.unique(st_all)

    # Precompute strictly leave-one-study-out periodontitis centroid directions per model
    u_loso = {}
    for mk, _ in models:
        Z = Z_by_m[mk]
        u_map = {}
        for s in uniq_studies:
            m_tr = (st_all != s)
            u = Z[m_tr & (y_all == 1)].mean(axis=0) - Z[m_tr & (y_all == 0)].mean(axis=0)
            u_map[s] = u / (np.linalg.norm(u) + 1e-12)
        u_loso[mk] = u_map

    for key in G["g"]["seeds"]:
        name = G["seeds"][key]
        it = cx.mk_main[name]
        rel, n_with = R.rel_median(cx, P, it)
        rows_h = [int(r) for r in H.row if it not in cx.cnts[int(r)]]
        rows_h = [r for r in rows_h if (m := cx.C.resolvable.get(cx.enc.regions[r])) is None or m[it]]
        xs_after, keep = [], []
        for r in rows_h:
            d = dict(cx.cnts[r])
            d[it] = max(2, round(rel * sum(d.values())))
            x = cx.encode(r, d)
            if (x["id"] == it).any():
                xs_after.append(x)
                keep.append(r)
        idx_before = np.array([row_to_idx[r] for r in keep], dtype=np.int64)
        st_keep = st_all[idx_before]
        seed_res = {"name": name, "n_samples": int(len(keep)), "insert_rel_abund": float(rel)}
        for mk, m in models:
            Z_after = forward_embed_only(cx, m, xs_after)
            Z_before = Z_by_m[mk][idx_before]
            delta = Z_after - Z_before
            norms = np.linalg.norm(delta, axis=1) + 1e-12
            u_mat = np.stack([u_loso[mk][s] for s in st_keep], axis=0)
            cos_vals = np.sum(delta * u_mat, axis=1) / norms
            p_val = float(wilcoxon(cos_vals, alternative="two-sided").pvalue) if len(cos_vals) >= 10 else None
            seed_res[mk] = {
                "mean_cos": float(cos_vals.mean()),
                "median_cos": float(np.median(cos_vals)),
                "ci_mean_cos": boot_ci_mean(cos_vals, n_boot=n_boot, seed=0),
                "share_positive": float((cos_vals > 0).mean()),
                "wilcoxon_p": p_val,
            }
            arr_fg[f"g__{key}__{mk}"] = cos_vals.astype(np.float32)
            print(f"g [{mk:9s}] +{name:26s} (n={len(keep)})  "
                  f"mean_cos={cos_vals.mean():+.3f}  >0={100*(cos_vals>0).mean():5.1f}%", flush=True)
        res_g[key] = seed_res
    return res_f, res_g, arr_fg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="all", choices=["all", "fg"],
                    help="all = run b/c/d/f/g from scratch; fg = merge f and g into existing results")
    a = ap.parse_args()
    assert R.SEL == R.ROOT / G["run"] and R.PLAQUE == G["sites"] and R.G_ROT == G["mask_groups"]
    assert R.N_ADD == G["c"]["max_samples"]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cx = R.Ctx(torch.device(a.device if torch.cuda.is_available() else "cpu"))
    P = cx.pool_rows(min_tax=G["min_taxa"])
    H = P[P.y == 0].reset_index(drop=True)
    models = (("oralfm", cx.model), ("untrained", cx.unt))

    if a.only == "fg":
        res = json.load(open(OUT / "f06_interp_results.json"))
        arr = dict(np.load(OUT / "f06_interp_arrays.npz"))
        res["grid_md5"] = md5(GRID)
        res["f"], res["g"], arr_fg = run_fg(cx, P, H, models, t0)
        arr.update(arr_fg)
        np.savez_compressed(OUT / "f06_interp_arrays.npz", **arr)
        json.dump(res, open(OUT / "f06_interp_results.json", "w"), indent=1)
        print("updated f+g in", OUT, f"({time.time() - t0:.0f}s)\nDONE_F06", flush=True)
        return

    pooled, strat, n_mixed, prev = R2.label_assoc(cx, P)
    ok = (prev >= G["min_prev"]) & cx.tgt               # 只遮种的模型只给种打分（属级 token 它不会猜）
    grp, role = cx.grp_of[cx.taxa], cx.role_of[cx.taxa]
    Pc, Pp = R.presence_corpus(cx), R.presence_pool(cx, P)
    res = {"grid_md5": md5(GRID), "markers_md5": md5(R.HERE / "x_interp_markers.tsv"),
           "n_pool": int(len(P)), "n_healthy": int(len(H)), "n_perio": int((P.y == 1).sum()),
           "n_studies": int(P.study.nunique()), "n_mixed_studies": int(n_mixed), "n_taxa_scored": int(ok.sum()), "species_only": cx.sp_only,
           "n_pathogen_scored": int((ok & (role == "pathogen")).sum()), "n_health_scored": int((ok & (role == "health")).sum()),
           "b": {}, "c": {}}
    arr = {"taxon": cx.name[cx.taxa].astype(str), "group": grp.astype(str), "role": role.astype(str), "prev": prev,
           "ok": ok, "lor_strat": strat, "lor_pooled": pooled, "token": cx.taxa}
    # ---- b：加入一个菌，各菌的升幅；以及升幅和标签差异的相关
    base = {k: R.base_dist(cx, m, H) for k, m in models}
    for key, name in G["seeds"].items():
        it = cx.mk_main[name]
        rel, n_with = R.rel_median(cx, P, it)
        sc = {}
        for k, m in models:
            sc[k], n = R.add_effect(cx, m, H, base[k], it, rel, 10 ** 9)
        sc["cooc_corpus"] = R.cooc(cx, Pc, [it])[0][0]
        sc["cooc_pool"] = R.cooc(cx, Pp, [it])[0][0]
        m_all = ok & (cx.taxa != it)
        path, heal = m_all & (role == "pathogen"), m_all & (role == "health")
        r = {"name": name, "n_samples": int(n), "insert_rel_abund": rel, "n_pool_with_seed": int(n_with), "n_taxa": int(m_all.sum()),
             "auc_pathogen_vs_rest": {}, "auc_pathogen_vs_health": {}, "rho_label_strat": {}, "rho_label_pooled": {}}
        for k, v in sc.items():
            r["auc_pathogen_vs_rest"][k] = auc(v[path], v[m_all & ~path])
            r["auc_pathogen_vs_health"][k] = auc(v[path], v[heal])
            r["rho_label_strat"][k] = R2.rho(v[m_all], strat[m_all])
            r["rho_label_pooled"][k] = R2.rho(v[m_all], pooled[m_all])
            arr[f"b__{key}__{k}"] = v
        res["b"][key] = r
        print(f"b {key} n {n}  AUROC " + json.dumps({k: round(v, 3) for k, v in r["auc_pathogen_vs_rest"].items()})
              + "  rho " + json.dumps({k: round(v, 3) for k, v in r["rho_label_strat"].items()}), flush=True)
    # ---- c：名单里的菌两两影响
    names = list(cx.M.name)
    toks = np.array([cx.mk_main[n] for n in names])
    cgrp, crole = cx.M.group.to_numpy(), cx.M.role.to_numpy()
    cols = cx.col[toks]
    mats = {"cooc_corpus": R.cooc(cx, Pc, toks)[0][:, cols], "cooc_pool": R.cooc(cx, Pp, toks)[0][:, cols]}
    n_add = {}
    for k, m in models:
        base = R.base_dist(cx, m, P)
        A = np.full((len(toks), len(toks)), np.nan)
        for i, it in enumerate(toks):
            rel, nw = R.rel_median(cx, P, int(it))
            if rel is None or nw < 10:
                continue
            d, n = R.add_effect(cx, m, P, base, int(it), rel, R.N_ADD)
            if d is not None:
                A[i] = d[cols]; n_add[names[i]] = int(n)
        mats[k] = A
        print(f"c {k} matrix done ({time.time() - t0:.0f}s)", flush=True)
    for k, M in mats.items():
        M = M.copy(); np.fill_diagonal(M, np.nan)
        res["c"][k] = R.pair_stats(M, cgrp, crole)
        arr[f"c__{k}"] = M
        print(f"c {k:12s} " + json.dumps({a_: (round(b_, 3) if isinstance(b_, float) else b_) for a_, b_ in res["c"][k].items()}), flush=True)
    res["c_n_add"] = n_add
    res["c_skipped"] = [n for n in names if n not in n_add]
    arr.update(c_names=np.array(names), c_group=cgrp.astype(str), c_role=crole.astype(str))
    # ---- d：删掉一个共现伙伴，被遮住的菌的预测概率降多少
    res["d"], arr_d = KO.run(cx, P.row.to_numpy(), G["d"], models)
    arr.update(arr_d)
    print(f"d done ({time.time() - t0:.0f}s)", flush=True)
    # ---- f & g：单菌上下文 512 维向量（输出②）与样本级 512 维向量偏移（输出③）
    res["f"], res["g"], arr_fg = run_fg(cx, P, H, models, t0)
    arr.update(arr_fg)
    print(f"f+g done ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(OUT / "f06_interp_arrays.npz", **arr)
    json.dump(res, open(OUT / "f06_interp_results.json", "w"), indent=1)
    print("wrote", OUT, f"({time.time() - t0:.0f}s)\nDONE_F06", flush=True)


if __name__ == "__main__":
    main()

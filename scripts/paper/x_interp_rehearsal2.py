"""图 6 试跑第二轮：四个候选格，只为决定哪些进正文。不训练任何模型。名单仍是 x_interp_markers.tsv（11-19 定，不改）。

  1 名单外的"同伴"是不是真的牙周炎菌：b 的升幅（不用标签）和各菌在患者 / 健康之间的差异（用标签）是否相关
  2 不用标签的样本打分：去掉样本里的红色复合体菌，模型认为"这里该有它们"的程度，能不能区分牙周炎和健康
  3 定植顺序：c 的矩阵里 红 -> 橙 和 橙 -> 红 是否不对称（直接读 c_mats.npz）
  4 背景依赖：同一个菌加到龈下菌斑、龈上菌斑、唾液里，模型预期的同伴是否跟着部位变，并且和该部位自己的共现对得上

usage (LAN, env fm-bench): python scripts/paper/x_interp_rehearsal2.py [--only 1,2,3,4]
写 runs_paper/x_interp_rehearsal/r2_{1,2,3,4}.json
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x_interp_rehearsal as R  # noqa: E402
from x_interp_rehearsal import OUT, auc, dump  # noqa: E402

RED = ["Porphyromonas gingivalis", "Tannerella forsythia", "Treponema denticola"]
SITES = {"subgingival": ["subgingival_plaque"], "supragingival": ["supragingival_plaque", "dental_plaque"],
         "saliva": ["saliva"]}
KNN = 50


def rho(a, b):
    return float(spearmanr(a, b)[0]) if len(a) >= 10 else None


def label_assoc(cx, P):
    """各菌在牙周炎 / 健康之间出现率的 log 优势比。pooled：所有样本放一起；strat：只在两类都有（各 >= 10）的研究内算，再在研究间平均。"""
    Pm = R.presence_pool(cx, P).tocsc()[:, cx.taxa].toarray()
    y, st = P.y.to_numpy().astype(int), P.study.to_numpy()

    def lor(m1, m0):
        a, b = Pm[m1].sum(0), Pm[m0].sum(0)
        return np.log((a + .5) / (m1.sum() - a + .5)) - np.log((b + .5) / (m0.sum() - b + .5))
    pooled = lor(y == 1, y == 0)
    per = [lor((st == s) & (y == 1), (st == s) & (y == 0)) for s in np.unique(st)
           if ((st == s) & (y == 1)).sum() >= 10 and ((st == s) & (y == 0)).sum() >= 10]
    return pooled, (np.mean(per, 0) if per else None), len(per), Pm.mean(0)


# ---------------------------------------------------------------- 1
def part1(cx):
    P = cx.pool_rows()
    H = P[P.y == 0].reset_index(drop=True)
    pooled, strat, n_st, prev = label_assoc(cx, P)
    ok = prev >= 0.02
    Pc, Pp = R.presence_corpus(cx), R.presence_pool(cx, P)
    grp, role = cx.grp_of[cx.taxa], cx.role_of[cx.taxa]
    out = {"n_pool": int(len(P)), "n_healthy": int(len(H)), "n_mixed_studies": n_st, "n_studies": int(P.study.nunique()),
           "note": "rho = Spearman across taxa between the label-free rise after inserting the seed and the label-based "
                   "log odds ratio (periodontitis vs healthy); off_list = taxa not in the marker list", "seeds": {}}
    truths = {"pooled": pooled} | ({"strat": strat} if strat is not None else {})
    base = {k: R.base_dist(cx, m, H) for k, m in (("oralfm", cx.model), ("untrained", cx.unt))}
    for s in R.SEEDS_B:
        it = cx.mk_main[s]
        rel, _ = R.rel_median(cx, P, it)
        sc = {k: R.add_effect(cx, m, H, base[k], it, rel, 10 ** 9)[0] for k, m in (("oralfm", cx.model), ("untrained", cx.unt))}
        sc["cooc_corpus"] = R.cooc(cx, Pc, [it])[0][0]
        sc["cooc_pool"] = R.cooc(cx, Pp, [it])[0][0]
        sc["cooc_pool_healthy"] = R.cooc(cx, R.presence_pool(cx, H), [it])[0][0]     # 和模型看到的样本完全相同
        m_all = ok & (cx.taxa != it)
        m_off = m_all & (grp == "")
        res = {"n_taxa": int(m_all.sum()), "n_off_list": int(m_off.sum())}
        for tn, t in truths.items():
            for k, v in sc.items():
                res[f"{k}__{tn}__all"], res[f"{k}__{tn}__off_list"] = rho(v[m_all], t[m_all]), rho(v[m_off], t[m_off])
            for k in ("oralfm", "cooc_corpus", "cooc_pool"):                         # 名单外升幅前 20 名：有多少在患者里更常见
                top = np.argsort(-np.where(m_off, sc[k], -np.inf))[:20]
                res[f"{k}__{tn}__top20_share_pos"] = float((t[top] > 0).mean())
                res[f"{k}__{tn}__top20_mean_lor"] = float(t[top].mean())
            res[f"base_rate_pos__{tn}"] = float((t[m_off] > 0).mean())
        top = np.argsort(-np.where(m_off, sc["oralfm"], -np.inf))[:20]
        res["top20_off_list"] = [dict(name=cx.name[cx.taxa[k]], delta=float(sc["oralfm"][k]), lor_pooled=float(pooled[k]),
                                      lor_strat=None if strat is None else float(strat[k]), prev=float(prev[k])) for k in top]
        out["seeds"][s] = res
        for tn in truths:
            print(f"1 +{s:26s} truth {tn:6s} " + "  ".join(
                f"{k} {res[f'{k}__{tn}__all']:+.3f}/{res[f'{k}__{tn}__off_list']:+.3f}" for k in sc)
                + f"  | top20 off-list more common in perio: fm {res[f'oralfm__{tn}__top20_share_pos']:.2f} "
                  f"cooc corpus {res[f'cooc_corpus__{tn}__top20_share_pos']:.2f} cooc pool {res[f'cooc_pool__{tn}__top20_share_pos']:.2f} "
                  f"base {res[f'base_rate_pos__{tn}']:.2f}", flush=True)
    dump(out, "r2_1.json")


# ---------------------------------------------------------------- 2
def strat_auc(y, s, st):
    v = [roc_auc_score(y[m], s[m]) for u in np.unique(st)
         if (m := st == u).sum() and y[m].sum() >= 10 and (1 - y[m]).sum() >= 10]
    return (float(np.mean(v)), len(v), float(np.mean(np.array(v) > 0.5))) if v else (None, 0, None)


def part2(cx):
    P0 = cx.pool_rows()
    Pc = R.presence_corpus(cx)
    Pc_n = sp.diags(1 / np.maximum(np.sqrt(np.asarray(Pc.sum(1)).ravel()), 1e-12)) @ Pc
    out = {"note": "target taxa are deleted from every sample first; score = log of the mean probability the model gives "
                   "them at masked positions. genus-level tokens of the same genera stay in the sample. "
                   "strat = mean AUROC within studies holding >= 10 samples of each class", "variants": {}}
    sets = {"red": np.concatenate([cx.mk_ids[n] for n in RED]),
            "pathogen_list": np.concatenate([cx.mk_ids[n] for n, r in zip(cx.M.name, cx.M.role) if r == "pathogen"])}
    for vn, tg in sets.items():
        tgs = set(tg.tolist())
        rows, xs, ds = [], [], []
        for r in P0.row:
            d = {k: v for k, v in cx.cnts[int(r)].items() if k not in tgs}
            if len(d) >= 8:
                rows.append(int(r)); ds.append(d); xs.append(cx.encode(r, d))
        P = P0.set_index("row").loc[rows].reset_index()
        y, st = P.y.to_numpy().astype(int), P.study.to_numpy()
        cols = cx.col[tg]
        sc = {}
        for k, m in (("oralfm", cx.model), ("untrained", cx.unt)):
            S = R.masked_mean_dist(cx, m, xs, [-1] * len(xs), rows)
            sc[k] = np.log(S[:, cols].sum(1) + 1e-9)
        # 近邻对照：去掉目标菌以后，在 16S 训练语料里找出现谱最像的 50 个样本，看它们带了多少目标菌
        ri = np.concatenate([np.full(len(d), i) for i, d in enumerate(ds)]); ci = np.concatenate([list(d) for d in ds])
        Q = sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(len(ds), cx.C.V))
        Qn = sp.diags(1 / np.sqrt(np.asarray(Q.sum(1)).ravel())) @ Q
        Sim = np.asarray((Qn @ Pc_n.T).todense())
        nb = np.argpartition(-Sim, KNN, axis=1)[:, :KNN]
        w = np.take_along_axis(Sim, nb, 1)
        has = np.asarray(Pc[:, tg].sum(1)).ravel()
        sc["knn_corpus"] = (w * has[nb]).sum(1) / w.sum(1)
        # 共现对照：样本里每个菌对目标菌的共现 log 比，取平均
        lr = np.zeros(cx.C.V); lr[cx.taxa] = R.cooc(cx, Pc, tg)[0].mean(0)
        sc["cooc_mean"] = np.array([np.mean([lr[k] for k in d]) for d in ds])
        sc["n_taxa"] = np.array([len(d) for d in ds], float)
        # 参考：被去掉的目标菌的真实相对丰度（模型看不到）
        sc["actual_abundance_ref"] = np.array([sum(v for k, v in cx.cnts[r].items() if k in tgs) / sum(cx.cnts[r].values()) for r in rows])
        res = {"n": int(len(P)), "n_perio": int(y.sum()), "n_studies": int(len(set(st)))}
        for k, s in sc.items():
            a, n_st, share = strat_auc(y, s, st)
            res[k] = dict(auroc_pooled=float(roc_auc_score(y, s)), auroc_strat=a, n_strat_studies=n_st, share_studies_above_half=share)
            print(f"2 {vn:14s} {k:22s} pooled {res[k]['auroc_pooled']:.3f}  within-study {a if a is None else round(a, 3)} "
                  f"({n_st} studies, {share if share is None else round(share, 2)} above 0.5)  n {len(P)}", flush=True)
        for site in P.body_site.unique():
            m = (P.body_site == site).to_numpy()
            if y[m].sum() >= 20 and (1 - y[m]).sum() >= 20:
                res[f"by_site__{site}"] = {k: float(roc_auc_score(y[m], s[m])) for k, s in sc.items()} | {"n": int(m.sum())}
        out["variants"][vn] = res
    dump(out, "r2_2.json")


# ---------------------------------------------------------------- 3
def part3(cx):
    z = np.load(OUT / "c_mats.npz")
    g = z["group"]
    red, ora = np.where(g == "red")[0], np.where(g == "orange")[0]
    out = {"note": "M[i, j] = effect of i on j. red->orange: rows red, columns orange. Classical expectation: red needs "
                   "orange (orange rises / is needed when red is there) more than the reverse", "res": {}}
    for k in ("oralfm_add", "oralfm_remove", "untrained_add", "untrained_remove", "cooc_corpus_logratio", "cooc_pool_logratio"):
        M = z[k]
        a, b = M[np.ix_(red, ora)].ravel(), M[np.ix_(ora, red)].T.ravel()          # 同一对菌，两个方向
        f = np.isfinite(a) & np.isfinite(b)
        out["res"][k] = dict(n_pairs=int(f.sum()), red_to_orange=float(a[f].mean()), orange_to_red=float(b[f].mean()),
                             share_red_to_orange_larger=float((a[f] > b[f]).mean()))
        r = out["res"][k]
        print(f"3 {k:22s} red->orange {r['red_to_orange']:+.3f}  orange->red {r['orange_to_red']:+.3f}  "
              f"red->orange larger in {r['share_red_to_orange_larger']:.2f} of {r['n_pairs']} pairs", flush=True)
    dump(out, "r2_3.json")


# ---------------------------------------------------------------- 4
def part4(cx):
    A = cx.pool_rows(plaque=False)
    Pl = cx.pool_rows()
    S = {k: A[A.body_site.isin(v)].reset_index(drop=True) for k, v in SITES.items()}
    H = {k: v[v.y == 0].reset_index(drop=True) for k, v in S.items()}
    pres = {k: R.presence_pool(cx, v) for k, v in S.items()}
    prev = {k: np.asarray(v.mean(0)).ravel()[cx.taxa] for k, v in pres.items()}
    role = cx.role_of[cx.taxa]
    out = {"n_site": {k: int(len(v)) for k, v in S.items()}, "n_healthy": {k: int(len(v)) for k, v in H.items()},
           "note": "delta[site] = rise after inserting the seed into healthy samples of that site (same inserted share "
                   "everywhere); cooc[site] = co-occurrence log ratio inside that site's samples of the perio task. "
                   "match = Spearman(delta[a], cooc[a]); cross = Spearman(delta[a], cooc[b]); diff = Spearman(delta[a] - "
                   "delta[b], cooc[a] - cooc[b]). A single global co-occurrence table gives diff = 0 by construction.",
           "seeds": {}}
    for mn, model in (("oralfm", cx.model), ("untrained", cx.unt)):
        base = {k: R.base_dist(cx, model, v) for k, v in H.items()}
        for s in R.SEEDS_B:
            it = cx.mk_main[s]
            rel, _ = R.rel_median(cx, Pl, it)
            d, n, co, ns = {}, {}, {}, {}
            for k in SITES:
                d[k], n[k] = R.add_effect(cx, model, H[k], base[k], it, rel, 10 ** 9)
                ns[k] = int(pres[k][:, it].sum())
                co[k] = R.cooc(cx, pres[k], [it])[0][0] if ns[k] >= 10 else None
            res = {"n_inserted": n, "n_site_samples_with_seed": ns, "pairs": {}, "pathogen_vs_rest": {}}
            for k in SITES:
                if d[k] is not None:
                    m = (prev[k] >= 0.02) & (cx.taxa != it)
                    res["pathogen_vs_rest"][k] = auc(d[k][m & (role == "pathogen")], d[k][m & (role != "pathogen")])
            ks = list(SITES)
            for i in range(3):
                for j in range(i + 1, 3):
                    a, b = ks[i], ks[j]
                    if any(x is None for x in (d[a], d[b], co[a], co[b])):
                        continue
                    m = (prev[a] >= 0.02) & (prev[b] >= 0.02) & (cx.taxa != it)
                    r = dict(n_taxa=int(m.sum()), delta_a_vs_delta_b=rho(d[a][m], d[b][m]),
                             match_a=rho(d[a][m], co[a][m]), match_b=rho(d[b][m], co[b][m]),
                             cross_a=rho(d[a][m], co[b][m]), cross_b=rho(d[b][m], co[a][m]),
                             cooc_a_vs_cooc_b=rho(co[a][m], co[b][m]),
                             diff=rho((d[a] - d[b])[m], (co[a] - co[b])[m]))
                    res["pairs"][f"{a}__{b}"] = r
                    print(f"4 {mn:9s} +{s:24s} {a:13s} vs {b:13s} n_ins {n[a]}/{n[b]}  match {r['match_a']:+.2f} {r['match_b']:+.2f}  "
                          f"cross {r['cross_a']:+.2f} {r['cross_b']:+.2f}  diff {r['diff']:+.3f}  "
                          f"(delta a~b {r['delta_a_vs_delta_b']:+.2f}, cooc a~b {r['cooc_a_vs_cooc_b']:+.2f}, taxa {r['n_taxa']})", flush=True)
            print(f"4 {mn:9s} +{s:24s} pathogen vs rest by site " + json_s(res["pathogen_vs_rest"]) + f"  seed in site {ns}", flush=True)
            out["seeds"].setdefault(s, {})[mn] = res
    dump(out, "r2_4.json")


def json_s(d):
    return " ".join(f"{k} {v if v is None else round(v, 3)}" for k, v in d.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="3,1,4,2")
    a = ap.parse_args()
    cx = R.Ctx(torch.device(a.device if torch.cuda.is_available() else "cpu"))
    for p in a.only.split(","):
        t = time.time()
        {"1": part1, "2": part2, "3": part3, "4": part4}[p](cx)
        print(f"part {p} done in {time.time() - t:.0f}s", flush=True)
    print("DONE_INTERP_REHEARSAL2", flush=True)


if __name__ == "__main__":
    main()

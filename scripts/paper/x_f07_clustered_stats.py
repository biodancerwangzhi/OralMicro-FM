"""Child-clustered mixed-effects (GLMM), GEE, and child-level validation for PRJEB86033 (Fig. 6a,b)."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.stats import chi2, fisher_exact, mannwhitneyu, norm, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402


@torch.no_grad()
def embed_rows(m, enc, rows, dev, bs=128):
    xs = [enc.encode(int(r)) for r in rows]
    parts = []
    for s in range(0, len(xs), bs):
        b = {k: v.to(dev) for k, v in collate(xs[s : s + bs]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            parts.append(m.pool(m(b), b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def fit_glmm(Xmat, y, clusters, names):
    gh_x, gh_w = hermgauss(21)
    gh_z, gh_p = gh_x * np.sqrt(2.0), gh_w / np.sqrt(np.pi)
    groups = [np.where(clusters == c)[0] for c in np.unique(clusters)]
    p = Xmat.shape[1]

    def nll(theta):
        beta, sigma = theta[:p], np.exp(theta[p])
        eta = Xmat @ beta
        tot = 0.0
        for idx in groups:
            e = eta[idx][:, None] + sigma * gh_z[None, :]
            ll = np.sum(y[idx][:, None] * e - np.logaddexp(0.0, e), axis=0)
            m = np.max(ll)
            tot -= m + np.log(np.sum(gh_p * np.exp(ll - m)) + 1e-300)
        return tot

    th0 = np.zeros(p + 1)
    th0[-1] = np.log(1.0)
    res = minimize(nll, th0, method="BFGS", options={"gtol": 1e-7})
    eps, k = 1e-5, p + 1
    H = np.zeros((k, k))
    f0 = nll(res.x)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ei[i] = eps
            ej = np.zeros(k)
            ej[j] = eps
            if i == j:
                H[i, i] = (nll(res.x + ei) - 2 * f0 + nll(res.x - ei)) / (eps**2)
            else:
                v = (
                    nll(res.x + ei + ej)
                    - nll(res.x + ei - ej)
                    - nll(res.x - ei + ej)
                    + nll(res.x - ei - ej)
                ) / (4 * eps**2)
                H[i, j] = H[j, i] = v
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    sigma = float(np.exp(res.x[-1]))
    icc = float((sigma**2) / (sigma**2 + np.pi**2 / 3.0))
    coefs = {}
    for i, nm in enumerate(names):
        b, s = float(res.x[i]), float(se[i])
        coefs[nm] = {
            "beta": b,
            "se": s,
            "or": float(np.exp(b)),
            "ci95": [float(np.exp(b - 1.96 * s)), float(np.exp(b + 1.96 * s))],
            "p": float(2 * norm.sf(abs(b / s))),
        }
    return {"nll": float(res.fun), "random_sd": sigma, "latent_icc": icc, "coefs": coefs}


def fit_gee_ind(Xmat, y, clusters, names):
    p = Xmat.shape[1]
    res = minimize(
        lambda b: np.sum(np.logaddexp(0.0, Xmat @ b) - y * (Xmat @ b)),
        np.zeros(p),
        method="BFGS",
    )
    b = res.x
    mu = 1.0 / (1.0 + np.exp(-(Xmat @ b)))
    bread = np.linalg.inv(Xmat.T @ (Xmat * (mu * (1.0 - mu))[:, None]))
    meat = np.zeros((p, p))
    uc = np.unique(clusters)
    for c in uc:
        idx = np.where(clusters == c)[0]
        u = Xmat[idx].T @ (y[idx] - mu[idx])
        meat += np.outer(u, u)
    G = len(uc)
    se = np.sqrt(np.diag((G / (G - 1)) * (bread @ meat @ bread)))
    return {
        nm: {
            "beta": float(b[i]),
            "se": float(se[i]),
            "or": float(np.exp(b[i])),
            "ci95": [float(np.exp(b[i] - 1.96 * se[i])), float(np.exp(b[i] + 1.96 * se[i]))],
            "p": float(2 * norm.sf(abs(b[i] / se[i]))),
        }
        for i, nm in enumerate(names)
    }


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sel = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
    model, enc, _, C, _ = PL.load(sel, ckpt="last", dev=dev)
    unt = PL.load(sel, C=C, ckpt="last", trained=False, seed=0, dev=dev)[0]

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    runs_df["row"] = runs_df["row"].astype(int)
    attr = pd.read_csv(ROOT / "data/preprocess/apps/caries/PRJEB86033_attr.tsv", sep="\t", dtype=str)
    r1 = runs_df[(runs_df.study == "PRJEB86033") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d1 = r1.merge(attr, on="run", how="inner").reset_index(drop=True)

    task_caries = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    tr_df = task_caries[task_caries.study != "PRJEB86033"].reset_index(drop=True)
    tr_df["row"] = tr_df["run"].map(C.row_of).astype(int)
    tr_df["y"] = tr_df["y"].astype(int)

    all_rows = np.unique(np.concatenate([d1.row.to_numpy(), tr_df.row.to_numpy()]))
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    X_fm = embed_rows(model, enc, all_rows, dev)
    X_un = embed_rows(unt, enc, all_rows, dev)
    tr_pos = np.array([row2pos[int(r)] for r in tr_df.row])
    te_pos = np.array([row2pos[int(r)] for r in d1.row])

    def fit_pred(X):
        sc = StandardScaler()
        clf = LogisticRegression(C=0.01, max_iter=1000).fit(sc.fit_transform(X[tr_pos]), tr_df.y.to_numpy())
        return clf.predict_proba(sc.transform(X[te_pos]))[:, 1]

    d1["fm_risk"] = fit_pred(X_fm)
    d1["un_risk"] = fit_pred(X_un)
    tp_num = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}
    d1["t"] = d1["timepoint"].map(tp_num)
    d1["tooth_id"] = d1["host_subject_id"] + ":" + d1["position"]

    # Stage 1a: 500 T1 healthy teeth, 64 children
    t1_h = d1[(d1.t == 1) & (d1.status_tooth == "H")].copy()
    fu = d1[d1.t > 1]
    t1_h = t1_h[t1_h.tooth_id.isin(set(fu["tooth_id"].unique()))].copy()
    onset_t = fu[fu.status_tooth == "C"].groupby("tooth_id")["t"].min()
    t1_h["onset_t"] = t1_h["tooth_id"].map(onset_t)
    t1_h["ever_c"] = t1_h["onset_t"].notna().astype(int)
    q33, q67 = np.percentile(t1_h["fm_risk"], [33.333, 66.667])
    t1_h["tert_ord"] = pd.cut(t1_h["fm_risk"], bins=[-1, q33, q67, 2], labels=[0, 1, 2]).astype(int)
    t1_h["is_mid"] = (t1_h["tert_ord"] == 1).astype(float)
    t1_h["is_high"] = (t1_h["tert_ord"] == 2).astype(float)
    t1_h["base_c2c"] = (t1_h["hostgroup"] == "C2C").astype(float)

    y = t1_h["ever_c"].to_numpy().astype(float)
    cl = t1_h["host_subject_id"].to_numpy()
    rz = (t1_h["fm_risk"].to_numpy() - t1_h["fm_risk"].mean()) / t1_h["fm_risk"].std()
    X_tert = np.column_stack([np.ones(len(t1_h)), t1_h["is_mid"], t1_h["is_high"]])
    X_ord = np.column_stack([np.ones(len(t1_h)), t1_h["tert_ord"].to_numpy().astype(float)])
    X_cont = np.column_stack([np.ones(len(t1_h)), rz])
    X_adj = np.column_stack([np.ones(len(t1_h)), t1_h["is_mid"], t1_h["is_high"], t1_h["base_c2c"]])
    X_adjc = np.column_stack([np.ones(len(t1_h)), rz, t1_h["base_c2c"]])

    glmm_0 = fit_glmm(np.ones((len(t1_h), 1)), y, cl, ["Intercept"])
    glmm_t = fit_glmm(X_tert, y, cl, ["Intercept", "Mid_vs_Low", "High_vs_Low"])
    glmm_o = fit_glmm(X_ord, y, cl, ["Intercept", "Tertile_trend"])
    glmm_c = fit_glmm(X_cont, y, cl, ["Intercept", "Risk_z"])
    glmm_a = fit_glmm(X_adj, y, cl, ["Intercept", "Mid_vs_Low", "High_vs_Low", "Baseline_C2C"])
    glmm_ac = fit_glmm(X_adjc, y, cl, ["Intercept", "Risk_z", "Baseline_C2C"])
    glmm_t["lrt_chi2"] = float(2 * (glmm_0["nll"] - glmm_t["nll"]))
    glmm_t["lrt_p"] = float(chi2.sf(glmm_t["lrt_chi2"], 2))
    glmm_o["lrt_p"] = float(chi2.sf(2 * (glmm_0["nll"] - glmm_o["nll"]), 1))
    glmm_c["lrt_p"] = float(chi2.sf(2 * (glmm_0["nll"] - glmm_c["nll"]), 1))

    gee_ind_t = fit_gee_ind(X_tert, y, cl, ["Intercept", "Mid_vs_Low", "High_vs_Low"])
    gee_ind_o = fit_gee_ind(X_ord, y, cl, ["Intercept", "Tertile_trend"])
    gee_ex_t = sm.GEE(y, X_tert, groups=cl, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    gee_ex_o = sm.GEE(y, X_ord, groups=cl, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()

    ch = t1_h.groupby("host_subject_id").agg(
        mean_risk=("fm_risk", "mean"), any_c=("ever_c", "max"), frac_c=("ever_c", "mean")
    ).reset_index()
    cq33, cq67 = np.percentile(ch["mean_risk"], [33.333, 66.667])
    ch["ctert"] = pd.cut(ch["mean_risk"], bins=[-1, cq33, cq67, 2], labels=["Low", "Mid", "High"])
    s_lo, s_hi = ch[ch.ctert == "Low"]["any_c"], ch[ch.ctert == "High"]["any_c"]
    ch_stats = {
        "n_children": int(len(ch)),
        "n_incident_children": int(ch.any_c.sum()),
        "auroc_any_new_caries": float(roc_auc_score(ch.any_c, ch.mean_risk)),
        "mw_p": float(mannwhitneyu(ch.loc[ch.any_c == 1, "mean_risk"], ch.loc[ch.any_c == 0, "mean_risk"]).pvalue),
        "spearman_frac_rho": float(spearmanr(ch.mean_risk, ch.frac_c).statistic),
        "spearman_frac_p": float(spearmanr(ch.mean_risk, ch.frac_c).pvalue),
        "tertile_rates": {
            g: {
                "n": int((ch.ctert == g).sum()),
                "n_inc": int(ch.loc[ch.ctert == g, "any_c"].sum()),
                "rate": float(ch.loc[ch.ctert == g, "any_c"].mean()),
            }
            for g in ["Low", "Mid", "High"]
        },
        "high_vs_low_fisher_p": float(
            fisher_exact([[int(s_hi.sum()), int((1 - s_hi).sum())], [int(s_lo.sum()), int((1 - s_lo).sum())]])[1]
        ),
    }

    rng = np.random.default_rng(42)
    cids = ch["host_subject_id"].to_numpy()
    by_c = {c: t1_h[t1_h.host_subject_id == c][["tert_ord", "ever_c"]].to_numpy() for c in cids}
    rds, rrs = [], []
    for _ in range(10000):
        arr = np.vstack([by_c[c] for c in rng.choice(cids, size=len(cids), replace=True)])
        hi, lo = arr[arr[:, 0] == 2, 1], arr[arr[:, 0] == 0, 1]
        if len(hi) and len(lo):
            rds.append(hi.mean() - lo.mean())
            rrs.append(hi.mean() / max(lo.mean(), 1e-6))
    boot = {
        "rd_mean": float(np.mean(rds)),
        "rd_ci95": [float(np.percentile(rds, 2.5)), float(np.percentile(rds, 97.5))],
        "rr_median": float(np.median(rrs)),
        "rr_ci95": [float(np.percentile(rrs, 2.5)), float(np.percentile(rrs, 97.5))],
    }

    t1_cf = t1_h[t1_h.hostgroup.isin(["H2H", "H2C"])].copy()
    q33c, q67c = np.percentile(t1_cf["fm_risk"], [33.333, 66.667])
    t1_cf["tert_ord"] = pd.cut(t1_cf["fm_risk"], bins=[-1, q33c, q67c, 2], labels=[0, 1, 2]).astype(int)
    X_cf_ord = np.column_stack([np.ones(len(t1_cf)), t1_cf["tert_ord"].to_numpy().astype(float)])
    y_cf = t1_cf["ever_c"].to_numpy().astype(float)
    cl_cf = t1_cf["host_subject_id"].to_numpy()
    cf_stats = {
        "n_teeth": int(len(t1_cf)),
        "n_children": int(t1_cf.host_subject_id.nunique()),
        "n_events": int(y_cf.sum()),
        "n_event_children": int(t1_cf.groupby("host_subject_id")["ever_c"].max().sum()),
        "gee_ind_trend": fit_gee_ind(X_cf_ord, y_cf, cl_cf, ["Intercept", "Tertile_trend"])["Tertile_trend"],
        "glmm_trend": fit_glmm(X_cf_ord, y_cf, cl_cf, ["Intercept", "Tertile_trend"])["coefs"]["Tertile_trend"],
    }

    # Stage 1b: exact ConfidentH (971 samples, 44 children)
    onset = d1[d1.status_tooth == "C"].groupby("tooth_id")["t"].min()
    d1["t_onset"] = d1["tooth_id"].map(onset)
    d1["rel_t"] = d1["t"] - d1["t_onset"]
    trans_teeth = d1[(d1.status_tooth == "H") & (d1.rel_t < 0)]["tooth_id"].unique()
    sub = d1[d1.tooth_id.isin(trans_teeth)].copy()
    conf = d1[d1.future_status_tooth == "ConfidentH"].copy()

    s1b = {
        "n_trans_teeth": int(len(trans_teeth)),
        "n_trans_children": int(sub.host_subject_id.nunique()),
        "n_conf_samples": int(len(conf)),
        "n_conf_children": int(conf.host_subject_id.nunique()),
        "by_rel_t_child": {},
    }
    ch_he = conf.groupby("host_subject_id")["fm_risk"].mean()
    for rt in [-4, -3, -2, -1, 0]:
        s_rt = sub[sub.rel_t == rt]
        ch_tr = s_rt.groupby("host_subject_id")["fm_risk"].mean()
        ov_ch = set(ch_tr.index) & set(ch_he.index)
        p_all = float(mannwhitneyu(ch_tr, ch_he).pvalue)
        auc_all = float(roc_auc_score([1] * len(ch_tr) + [0] * len(ch_he), list(ch_tr) + list(ch_he)))
        comb = pd.concat([
            s_rt[["host_subject_id", "fm_risk"]].assign(tr=1.0),
            conf[["host_subject_id", "fm_risk"]].assign(tr=0.0),
        ])
        X_ols = np.column_stack([np.ones(len(comb)), comb["tr"].to_numpy()])
        b_ols = np.linalg.lstsq(X_ols, comb["fm_risk"].to_numpy(), rcond=None)[0]
        resid = comb["fm_risk"].to_numpy() - X_ols @ b_ols
        bread = np.linalg.inv(X_ols.T @ X_ols)
        meat = np.zeros((2, 2))
        uc = comb["host_subject_id"].unique()
        for c in uc:
            idx = np.where(comb["host_subject_id"].to_numpy() == c)[0]
            u = X_ols[idx].T @ resid[idx]
            meat += np.outer(u, u)
        se_cr = np.sqrt(np.diag((len(uc) / (len(uc) - 1)) * (bread @ meat @ bread)))
        p_cr = float(2 * norm.sf(abs(b_ols[1] / se_cr[1])))
        s1b["by_rel_t_child"][str(rt)] = {
            "n_teeth": int(len(s_rt)),
            "n_children": int(len(ch_tr)),
            "n_overlap_with_confH_children": int(len(ov_ch)),
            "cluster_robust_diff": float(b_ols[1]),
            "cluster_robust_se": float(se_cr[1]),
            "cluster_robust_p": p_cr,
            "child_mean_auroc": auc_all,
            "child_mean_mw_p": p_all,
        }

    for col, tag in [("fm_risk", "oralfm"), ("un_risk", "untrained")]:
        p_m1 = sub[sub.rel_t == -1][["tooth_id", "host_subject_id", col]].rename(columns={col: "r_m1"})
        p_0 = sub[sub.rel_t == 0][["tooth_id", "host_subject_id", col]].rename(columns={col: "r_0"})
        pm = p_m1.merge(p_0, on=["tooth_id", "host_subject_id"])
        pm["delta"] = pm["r_0"] - pm["r_m1"]
        ch_pm = pm.groupby("host_subject_id")["delta"].mean()
        d_tooth = float(pm["delta"].mean())
        p_tooth = float(wilcoxon(pm["delta"]).pvalue)
        d_child = float(ch_pm.mean())
        p_child = float(wilcoxon(ch_pm).pvalue)
        s1b[f"paired_{tag}"] = {
            "n_teeth": int(len(pm)),
            "n_children": int(len(ch_pm)),
            "tooth_mean_delta": d_tooth,
            "tooth_wilcoxon_p": p_tooth,
            "child_mean_delta": d_child,
            "child_pct_inc": float((ch_pm > 0).mean()),
            "child_wilcoxon_p": p_child,
        }
        print(
            f"Stage1b paired {tag}: teeth={len(pm)} (d={d_tooth:+.3f}, P={p_tooth:.3e}) | "
            f"children={len(ch_pm)} (d={d_child:+.3f}, inc={(ch_pm > 0).mean()*100:.1f}%, P={p_child:.3e})"
        )

    out = {
        "stage1a": {
            "n_teeth": int(len(t1_h)),
            "n_children": int(t1_h.host_subject_id.nunique()),
            "glmm_tertile": glmm_t,
            "glmm_trend": glmm_o,
            "glmm_cont": glmm_c,
            "glmm_adj_c2c_tertile": glmm_a,
            "glmm_adj_c2c_cont": glmm_ac,
            "gee_ind_tertile": gee_ind_t,
            "gee_ind_trend": gee_ind_o,
            "gee_exch_high_vs_low_or": float(np.exp(gee_ex_t.params[2])),
            "gee_exch_high_vs_low_p": float(gee_ex_t.pvalues[2]),
            "gee_exch_trend_p": float(gee_ex_o.pvalues[1]),
            "gee_exch_corr": float(gee_ex_t.cov_struct.dep_params),
            "child_level": ch_stats,
            "child_bootstrap": boot,
            "caries_free_subset": cf_stats,
        },
        "stage1b": s1b,
    }
    p_out = ROOT / "runs_paper/f07/c1_clustered_stats.json"
    json.dump(out, open(p_out, "w"), indent=2)
    print("SAVED_OK", p_out)


if __name__ == "__main__":
    main()

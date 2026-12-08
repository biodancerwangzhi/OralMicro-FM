"""A4-3 (opposite-direction species within a genus) and A4-4 (abundance recoverable from embeddings).
Writes results/a4_extra.md. A4-3 needs a species table (skipped on the MGnify benchmark);
A4-4 uses whichever of its embeddings exist."""
import glob, os, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, norm
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from benchlib import load_runs, load_counts, load_names, FEAT, EMB, RES, TASKS_DIR, DISEASE

RUNS = {r: i for i, r in enumerate(load_runs())}
out = []

# ---------- A4-3 ----------
def a4_3():
    global out
    S = load_counts("species"); sp = load_names("species")
    lin = pd.read_csv(f"{FEAT}/species_lineage.tsv", sep="\t").set_index("species").reindex(sp)
    L = np.log(S + 0.5); CLR = L - L.mean(1, keepdims=True)
    rows = []
    for t in [t for t in DISEASE if os.path.exists(f"{TASKS_DIR}/{t}.tsv")]:
        d = pd.read_csv(f"{TASKS_DIR}/{t}.tsv", sep="\t", dtype={"y": str})
        d["row"] = d.run.map(RUNS)
        idx = d.row.values.astype(int)
        keep = np.where(lin.resolved.fillna(False).values.astype(bool) & ((S[idx] > 0).mean(0) >= 0.10))[0]
        zs, ks = np.zeros(len(keep)), 0
        for st, x in d.groupby("study"):
            a, b = x[x.y == "1"].row.values.astype(int), x[x.y == "0"].row.values.astype(int)
            if len(a) < 10 or len(b) < 10: continue
            ks += 1
            for j, c in enumerate(keep):
                p = mannwhitneyu(CLR[a, c], CLR[b, c]).pvalue
                s = np.sign(np.median(CLR[a, c]) - np.median(CLR[b, c])) or 1
                zs[j] += s * norm.isf(max(p, 1e-300) / 2)
        if ks == 0: continue
        Z = zs / np.sqrt(ks)
        for j, c in enumerate(keep):
            rows.append(dict(task=t, studies=ks, species=sp[c], genus=lin.genus.iloc[c], Z=Z[j]))
    E = pd.DataFrame(rows)
    sig = E[E.Z.abs() > 3]
    summ, ex = [], []
    for t, x in E.groupby("task"):
        s = sig[sig.task == t]
        opp = s.groupby("genus").Z.agg(lambda z: (z > 0).any() and (z < 0).any())
        opp = opp[opp].index.tolist()
        summ.append(dict(task=t, studies=x.studies.iloc[0], species_tested=len(x), significant=len(s),
                         genera_with_sig=s.genus.nunique(), genera_opposite=len(opp), opposite=", ".join(opp[:8])))
        for g in opp[:4]:
            y = s[s.genus == g].sort_values("Z")
            ex.append(dict(task=t, genus=g, up="; ".join(f"{r.species} ({r.Z:+.1f})" for r in y[y.Z > 0].itertuples()),
                           down="; ".join(f"{r.species} ({r.Z:+.1f})" for r in y[y.Z < 0].itertuples())))
    out += ["## A4-3 species within one genus with opposite disease association",
            "Stouffer-combined per-study Mann-Whitney on species CLR; resolved species, prevalence >=10%; significant = |Z|>3\n",
            pd.DataFrame(summ).to_markdown(index=False), "", pd.DataFrame(ex).to_markdown(index=False), ""]
    E.to_csv(f"{RES}/a4_3_species_z.tsv", sep="\t", index=False)


if os.path.exists(f"{FEAT}/species_counts.npz"):
    a4_3()

# ---------- A4-4 ----------
run2study = pd.concat([pd.read_csv(f, sep="\t", usecols=["run", "study"]) for f in glob.glob(f"{TASKS_DIR}/*.tsv")
                       if not f.endswith("summary.tsv")]).drop_duplicates("run")
run2study["row"] = run2study.run.map(RUNS)
rng = np.random.default_rng(0)
sub = run2study.sample(min(12000, len(run2study)), random_state=0)
rows_ = sub.row.values.astype(int)
studies = sub.study.values
ust = np.unique(studies); fold_of = dict(zip(ust, rng.integers(0, 5, len(ust))))
fold = np.array([fold_of[s] for s in studies])

G = load_counts("genus"); gn = load_names("genus")
RA = G / G.sum(1, keepdims=True)
top = np.argsort(-RA.mean(0))[:30]
Y = np.log10(RA[rows_][:, top] + 1e-5)

feats = {"pres:genus (control)": (G[rows_] > 0).astype(float)}
for n in ["mgm_base_mean", "mgm_base_last", "wp6m_base_last", "wp170m_base_mean",
          "mgm2_small_base_cls", "mgm2_xlarge_base_cls"]:
    if not os.path.exists(f"{EMB}/{n}.npy"): continue
    feats[n] = np.load(f"{EMB}/{n}.npy").astype(np.float64)[rows_]

res = {}
for n, X in feats.items():
    P = np.zeros_like(Y)
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(sc.transform(X[tr]), Y[tr])
        P[te] = m.predict(sc.transform(X[te]))
    r2 = 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    res[n] = r2
    print(n, np.median(r2).round(3), flush=True)
R = pd.DataFrame(res, index=gn[top]).T
summ = pd.DataFrame({"median_R2": R.median(1), "min_R2": R.min(1), "top5_genera_mean_R2": R.iloc[:, :5].mean(1)})
out += ["## A4-4 recover log10 relative abundance of the 30 most abundant genera from embeddings",
        f"ridge, 5-fold grouped by study, {len(rows_)} runs\n", summ.round(3).to_markdown(), "",
        R.round(2).T.to_markdown(), ""]
open(f"{RES}/a4_extra.md", "w").write("\n".join(out))
print("\n".join(out))

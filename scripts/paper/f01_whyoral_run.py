"""图 1 a–d 的全部数字。只读 f01_whyoral_grid.json 定的口径，写一个结果 json，画图脚本只读它。

usage (LAN, env fm-bench):
  python scripts/paper/f01_whyoral_run.py            # 算 a b c d（和不画的 d_niche），写 runs_paper/f01/f01_whyoral_results.json
  python scripts/paper/f01_whyoral_run.py --only b   # 只重算一格，其余格沿用已有结果
然后把结果 json 拷到本机同一路径，跑 python3 scripts/paper/f01_whyoral_plot.py。
"""
import argparse, hashlib, json, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRID = HERE / "f01_whyoral_grid.json"
G = json.load(open(GRID))
OUT = ROOT / G["out"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def names(p):
    return [l.rstrip("\n") for l in open(p) if l.strip()]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def species_hmt(info):
    t = pd.read_csv(info, sep="\t", usecols=["hmt", "species"]).drop_duplicates()
    return t.groupby("species").hmt.agg(lambda s: "/".join(sorted(set(s)))).to_dict()


# ── a ────────────────────────────────────────────────────────────────────────
def panel_a(g):
    F = ROOT / g["feat"]
    runs = names(F / "runs.txt"); ri = {r: i for i, r in enumerate(runs)}
    sn, gn = names(F / "species_names.txt"), names(F / "genus_names.txt")
    S, Gm = sp.load_npz(F / "species_counts.npz"), sp.load_npz(F / "genus_counts.npz")
    t = pd.read_csv(ROOT / g["task"], sep="\t", usecols=["run", "study", "y"])
    zg = g["zoom_genus"]
    zcols = [i for i, n in enumerate(sn) if n.split(" ")[0] == zg]
    hmt = species_hmt(ROOT / g["hmt"])

    def rel(M, rows):
        X = M[rows].toarray().astype(np.float64)
        return X / np.maximum(X.sum(1, keepdims=True), 1)

    grp = {}
    for key, y in (("control", g["y_control"]), ("case", g["y_case"])):
        rows = np.array([ri[r] for r in t.run[t.y == y]])
        gm, sm = rel(Gm, rows).mean(0), rel(S, rows).mean(0)
        comp = [float(gm[gn.index(x)]) for x in g["genera"]]
        share = sm[zcols] / sm[zcols].sum()
        grp[key] = dict(n_runs=int(len(rows)), n_studies=int(t.study[t.y == y].nunique()),
                        genus=comp + [1 - sum(comp)], gm=gm, sm=sm, share=share)
    zi = {sn[c]: k for k, c in enumerate(zcols)}

    eps, mpg = 1e-6, g["min_per_group"]
    ycase = t.y.to_numpy() == g["y_case"]
    yctl = t.y.to_numpy() == g["y_control"]
    allrows = np.array([ri[r] for r in t.run])
    Sr, Gr = rel(S, allrows), rel(Gm, allrows)
    studies = [st for st in t.study.unique()
               if ((t.study == st) & ycase).sum() >= mpg and ((t.study == st) & yctl).sum() >= mpg]

    def lfc(x, m):
        return float(np.log2((x[m & ycase].mean() + eps) / (x[m & yctl].mean() + eps)))

    def stats_for(x):
        """pooled log2FC, MWU p, and per-study sign agreement for one per-run abundance vector"""
        allm = np.ones(len(t), bool)
        pooled = lfc(x, allm)
        p = float(stats.mannwhitneyu(x[ycase], x[yctl], alternative="two-sided").pvalue)
        per = [lfc(x, (t.study == st).to_numpy()) for st in studies]
        same = int(sum(np.sign(v) == np.sign(pooled) for v in per if v != 0))
        return dict(log2fc=pooled, mwu_p=p, n_studies=len(studies), n_same_direction=same)

    def sp_rows(lst):
        out = []
        for s in lst:
            j = sn.index(s)
            out.append(dict(name=s, hmt=hmt.get(s, ""), **stats_for(Sr[:, j]),
                            share_control=float(grp["control"]["share"][zi[s]]),
                            share_case=float(grp["case"]["share"][zi[s]]),
                            rel_control=float(grp["control"]["sm"][j]), rel_case=float(grp["case"]["sm"][j])))
        return out

    c, d = grp["control"], grp["case"]
    return dict(genera=g["genera"] + ["Other"], zoom_genus=zg,
                n={k: dict(runs=v["n_runs"], studies=v["n_studies"]) for k, v in grp.items()},
                genus_control=c["genus"], genus_case=d["genus"],
                zoom_genus_rel=dict(control=float(c["sm"][zcols].sum()), case=float(d["sm"][zcols].sum())),
                zoom_genus_stats=stats_for(Gr[:, gn.index(zg)]),
                zoom_unresolved_share=dict(control=float(c["share"][zi[f"{zg} (unresolved)"]]),
                                           case=float(d["share"][zi[f"{zg} (unresolved)"]])),
                health_species=sp_rows(g["health_species"]), disease_species=sp_rows(g["disease_species"]),
                cosine_genus=cos(c["gm"], d["gm"]), cosine_species=cos(c["share"], d["share"]),
                cosine_species_all=cos(c["sm"], d["sm"]))


# ── b ────────────────────────────────────────────────────────────────────────
def panel_b(g):
    k = g["k"]
    hmt2genus = {}
    with open(ROOT / g["info"]) as f:
        f.readline()
        for line in f:
            p = line.strip().split("\t")
            hmt2genus[p[0]] = (p[1], p[2])
    seqs, cur, buf = {}, None, []
    with open(ROOT / g["fasta"]) as f:
        for line in f:
            if line.startswith(">"):
                if cur and cur in hmt2genus:
                    seqs[cur] = "".join(buf)
                cur, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip().upper())
    if cur and cur in hmt2genus:
        seqs[cur] = "".join(buf)
    per = defaultdict(list)
    for sid, s in seqs.items():
        h, gen = hmt2genus[sid]
        per[h].append((len(s), s, gen))
    reps = {}
    for h, e in per.items():
        e.sort(reverse=True)
        reps[h] = (e[0][1], e[0][2])

    vocab = sorted({"".join("ACGT"[(i >> (2 * (k - 1 - j))) & 3] for j in range(k)) for i in range(4 ** k)})

    def vec(seq):
        c = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
        v = np.array([c.get(km, 0) for km in vocab], dtype=np.float64)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    (a12, b12), (a4, b4), mn = g["v12"], g["v4"], g["min_fragment_len"]
    v12, v4, gmap = {}, {}, {}
    for h, (s, gen) in reps.items():
        if len(s) < b4:
            continue
        f12, f4 = s[a12:b12], s[a4:b4]
        if len(f12) < mn or len(f4) < mn:
            continue
        v12[h], v4[h], gmap[h] = vec(f12), vec(f4), gen
    same = np.array([float(v12[h] @ v4[h]) for h in v12])
    hs = list(v4)
    rng = np.random.default_rng(g["seed"])
    cross, tries, N = [], 0, g["n_cross_pairs"]
    while len(cross) < N and tries < N * 20:
        i, j = rng.choice(len(hs), 2, replace=False)
        if gmap[hs[i]] != gmap[hs[j]]:
            cross.append(float(v4[hs[i]] @ v4[hs[j]]))
        tries += 1
    cross = np.array(cross)
    u, p = stats.mannwhitneyu(same, cross, alternative="less")
    return dict(n_hmt=len(same), n_cross=len(cross), mean_same=float(same.mean()), mean_cross=float(cross.mean()),
                ratio=float(cross.mean() / same.mean()), mwu_u=float(u), mwu_p=float(p),
                same=np.round(same, 6).tolist(), cross=np.round(cross, 6).tolist(),
                v12=g["v12"], v4=g["v4"], gene_len=g["gene_len"], vregions=g["vregions"])


# ── c ────────────────────────────────────────────────────────────────────────
def panel_c(g):
    C = ROOT / g["corpus"]
    v = pd.read_csv(C / "vocab.tsv", sep="\t", keep_default_na=False)
    r = pd.read_csv(C / "resolvable.tsv", sep="\t")
    sp_tok = set(v.token[v.kind == "species"])
    total = len(sp_tok)
    res = [int(r.token[(r.region == reg)].isin(sp_tok).sum()) for reg in g["regions"]]
    return dict(regions=g["regions"], total=total, resolved=res, collapsed=[total - x for x in res],
                right=g["right"])


# ── d_niche（11-17 起不画，留给补充图）────────────────────────────────────────────────────────────────────────
def panel_d_niche(g):
    F = ROOT / g["feat"]
    runs = names(F / "runs.txt"); ri = {r: i for i, r in enumerate(runs)}
    t = pd.read_csv(ROOT / g["site_task"], sep="\t", usecols=["run", "body_site"])
    t = t[t.run.isin(ri)]
    rows = {s: np.array([ri[r] for r in t.run[t.body_site == s]]) for s in g["sites"]}
    rng = np.random.default_rng(g["seed"])
    N, out = g["n_per_site"], {}
    for level in ("genus", "species"):
        M = sp.load_npz(F / f"{level}_counts.npz")
        cen = {}
        for s in g["sites"]:
            rr = rows[s] if len(rows[s]) <= N else rng.choice(rows[s], N, replace=False)
            X = np.log(M[rr].toarray() + 0.5)
            cen[s] = (X - X.mean(1, keepdims=True)).mean(0)
        out[level] = [1 - float(np.mean([cos(cen[s], cen[o]) for o in g["sites"] if o != s])) for s in g["sites"]]
    sn = names(F / "species_names.txt")
    S = sp.load_npz(F / "species_counts.npz")
    X = np.log1p(S[:, [sn.index(x) for x in g["cooc_species"]]].toarray().astype(np.float64))
    rho = stats.spearmanr(X).statistic
    return dict(sites=g["sites"], n_runs={s: int(len(rows[s])) for s in g["sites"]},
                n_used={s: int(min(len(rows[s]), N)) for s in g["sites"]},
                divergence_genus=out["genus"], divergence_species=out["species"],
                ratio=float(np.mean(out["species"]) / np.mean(out["genus"])),
                cooc_species=g["cooc_species"], cooc_n_runs=int(X.shape[0]),
                rho=np.round(rho, 6).tolist(), complexes=g["complexes"])


# ── d 泛生态语料 ──────────────────────────────────────────────────────────────
def panel_d(g):
    e = pd.read_csv(ROOT / g["env_table"], sep="\t", dtype=str, usecols=[0, 1, 2], keep_default_na=False)
    e.columns = ["sid", "env", "tag"]
    human = e.env.str.contains("animal;human", regex=False)
    tags = e.tag.str.split(";")
    top = e.env.str.split("|").str[0].str.split(";").str[0]
    cat = np.select([human & tags.apply(lambda t: "oral" in t), human & tags.apply(lambda t: "gut" in t), human,
                     top == "animal", top == "soil", top == "aquatic", top == "plant", top == ""],
                    g["categories"], default="Other")
    counts = pd.Series(cat).value_counts()
    env = [dict(name=c, n=int(counts.get(c, 0))) for c in g["categories"] + ["Other"]]
    n_total = int(len(e))

    bench = set(names(ROOT / g["bench_runs"]))
    ma = set(e.sid.str.split(".").str[0]) & bench
    m = pd.read_csv(ROOT / g["mgnify_oral"], sep="\t", dtype=str)
    mg = set(m.run_accession.dropna())
    for x in m.ena_run_accessions.dropna():
        mg.update(x.replace(";", ",").split(","))
    mg &= bench

    F = ROOT / g["feat"]
    gn = names(F / "genus_names.txt")
    Gm = sp.load_npz(F / "genus_counts.npz")
    col_reads = np.asarray(Gm.sum(0)).ravel()
    keep = np.array([x not in g["vocab_exclude"] for x in gn])
    unassigned_frac = float(col_reads[~keep].sum() / col_reads.sum())
    gn, col_reads = [x for x, k in zip(gn, keep) if k], col_reads[keep]
    vocab = {}
    mgm = {l.split(",")[0].strip().removeprefix("g__") for l in open(ROOT / g["vocab"]["MGM"]) if not l.startswith("#")}
    wp = {k[3:] for k in json.load(open(ROOT / g["vocab"]["Waypoint"])) if k.startswith("g__")}
    for name, vs in (("MGM", mgm), ("Waypoint", wp)):
        idx = [i for i, x in enumerate(gn) if x in vs]
        vocab[name] = dict(genera_in=len(idx), genera_total=len(gn), reads_frac=float(col_reads[idx].sum() / col_reads.sum()),
                           missing_top=[gn[i] for i in np.argsort(-col_reads) if gn[i] not in vs][:10])
    return dict(n_samples=n_total, env=env, n_bench=len(bench), in_microbeatlas=len(ma), in_mgnify=len(mg),
                mgnify_oral_samples=int(m.sample_accession.nunique()), vocab=vocab,
                unassigned_reads_frac=unassigned_frac)


INPUTS = {"a": lambda g: [g["task"], g["feat"] + "/species_counts.npz", g["feat"] + "/genus_counts.npz", g["hmt"]],
          "b": lambda g: [g["fasta"], g["info"]],
          "c": lambda g: [g["corpus"] + "/vocab.tsv", g["corpus"] + "/resolvable.tsv"],
          "d": lambda g: [g["env_table"], g["bench_runs"], g["mgnify_oral"], g["feat"] + "/genus_counts.npz",
                          g["vocab"]["MGM"], g["vocab"]["Waypoint"]],
          "d_niche": lambda g: [g["site_task"], g["feat"] + "/species_counts.npz", g["feat"] + "/genus_counts.npz"]}
PANELS = {"a": panel_a, "b": panel_b, "c": panel_c, "d": panel_d, "d_niche": panel_d_niche}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(PANELS), help="recompute these panels, keep the rest")
    a = ap.parse_args()
    todo = a.only or list(PANELS)
    R = json.load(open(OUT)) if (a.only and OUT.exists()) else {}
    gmd5 = md5(GRID)
    if R and R.get("grid_md5") != gmd5:
        raise SystemExit(f"grid changed since {OUT} was written; rerun all panels (no --only)")
    R.update(figure=G["figure"], grid_md5=gmd5, written=time.strftime("%Y-%m-%d %H:%M"))
    R.setdefault("inputs", {})
    for p in todo:
        t0 = time.time()
        R[p] = PANELS[p](G[p])
        R["inputs"][p] = {f: md5(ROOT / f) for f in INPUTS[p](G[p])}
        print(f"[f01] {p} done in {time.time() - t0:.0f}s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT, "w"), indent=1)
    print("wrote", OUT)

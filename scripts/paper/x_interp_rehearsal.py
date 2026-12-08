"""图 6（可解释性，牙周炎）的试跑：不是正式结果，只用来决定图 6 哪些格进正文。不训练任何模型（只有线性探针）。

已知菌名单在 x_interp_markers.tsv，11-19 在看到结果之前定下。算三格的数：
  b 加入一个菌，模型预期谁会跟着来：样本里插入这个菌，看被遮位置上各菌预测概率的变化（零样本，不用标签）
  c 把 b 对名单里的菌两两做一遍，得到影响矩阵，问"同一复合体的菌对"是不是比"不同复合体的菌对"影响更强；
    另算一种去除法：去掉菌 i 以后，被遮住的菌 j 还能不能猜出来
  d 去掉一个菌，牙周炎探针的得分变多少（探针和 benchmark 一样，按研究分 5 折，每个样本用没见过它所在研究的那个探针）
对照：同结构未训练网络；训练语料里的简单共现；种级 CLR + 同一个探针（d）。

usage (LAN, env fm-bench):
  python scripts/paper/x_interp_rehearsal.py [--device cuda] [--only b,c,d]
写 runs_paper/x_interp_rehearsal/{b,c,d}.json 和中间矩阵。
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
import f03_pretrain_run as F  # noqa: E402  （只借 run_counts）

import probe  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"     # 11-22 换成最终输入的选定格；之前是 gs_hybrid/s2/d512_l8_h8_lr0.0005_m0.3
UNT = ROOT / "runs_paper/f03/untrained"
B16 = ROOT / "bench"
BD16 = bench_data(B16)
OUT = ROOT / "runs_paper/x_interp_rehearsal"
PLAQUE = ["subgingival_plaque", "dental_plaque", "supragingival_plaque"]
G_ROT = 4            # 每个样本的菌分 4 组轮流遮
N_ADD = 600          # 每个被插入的菌最多用多少个样本
N_RM = 800           # 去除法最多用多少个样本
SEEDS_B = ["Porphyromonas gingivalis", "Tannerella forsythia", "Treponema denticola", "Streptococcus sanguinis"]
DISEASE_G, HEALTH_G = {"red", "orange"}, {"yellow", "purple", "blue"}
COMPLEX = {"red", "orange", "yellow", "green", "purple", "blue"}


def dump(obj, name):
    json.dump(obj, open(OUT / name, "w"), indent=1)
    print("wrote", OUT / name, flush=True)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 2 or len(neg) < 2:
        return None
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


class Override:
    """让 encode 读我们给的 token 和读数（插入或去掉一个菌以后的），其余步骤和原来完全一样。"""

    def __init__(self, C):
        self.orig, self.cur = C.run_tokens, None
        C.run_tokens = self

    def __call__(self, row):
        return self.cur if self.cur is not None else self.orig(row)


class Ctx:
    def __init__(self, dev):
        self.dev = dev
        self.model, self.enc, self.args, self.C, _ = PL.load(SEL, dev=dev)            # last：遮盖预测，和图 3 b 一样
        self.unt = PL.load(SEL, C=self.C, trained=False, seed=0, dev=dev)[0]
        self.best = PL.load(SEL, C=self.C, ckpt="best", dev=dev)[0]                   # best：嵌入，和 benchmark 一样
        self.unt_b = PL.load(UNT, C=self.C, ckpt="last", dev=dev)[0]                  # benchmark 里未训练对照的那份权重
        C = self.C
        self.ov = Override(C)
        self.taxa = np.where(C.is_taxon)[0]
        self.col = -np.ones(C.V, np.int64); self.col[self.taxa] = np.arange(len(self.taxa))
        self.taxa_t = torch.as_tensor(self.taxa, device=dev)
        # 只遮种的模型（mask_sp）只会猜种：只遮种的位置，预测只在种 token 上归一，属级 token 的列恒为 0
        self.sp_only = bool(getattr(self.enc, "mask_sp", False))
        self.tgt = C.is_species[self.taxa] if self.sp_only else np.ones(len(self.taxa), bool)
        self.tgt_t = torch.as_tensor(self.tgt, device=dev)
        self.name = C.vocab.name.to_numpy()
        M = pd.read_csv(HERE / "x_interp_markers.tsv", sep="\t", comment="#")
        ids = {}
        for n in M.name:
            t = np.where((self.name == n) & C.is_species)[0]
            assert len(t), f"marker not in vocab: {n}"
            ids[n] = t
        self.M, self.mk_ids = M, ids
        self.grp_of = np.full(C.V, "", object); self.role_of = np.full(C.V, "", object)
        for n, g, r in zip(M.name, M.group, M.role):
            self.grp_of[ids[n]] = g; self.role_of[ids[n]] = r
        nr = C.vocab.n_runs.to_numpy()
        self.mk_main = {n: int(t[np.argmax(nr[t])]) for n, t in ids.items()}          # 一个名字多个 token：取最常见的
        t = pd.read_csv(BD16 / "tasks/perio.tsv", sep="\t")
        t["row"] = t.run.map(C.row_of)
        assert t.row.notna().all()
        t["row"] = t.row.astype(int)
        print("perio task:", len(t), "runs; corpus split:", C.runs.split.to_numpy()[t.row].tolist().count("heldout"),
              "heldout of", len(t), "| qc==1:", int((C.runs.qc.to_numpy()[t.row] == 1).sum()), flush=True)
        assert not np.isin(C.runs.split.to_numpy()[t.row], ["train", "val"]).any()     # 规则 A
        self.task = t
        self.cnts = {int(r): F.run_counts(C, self.enc, int(r)) for r in t.row}

    def encode(self, row, d):
        tok = np.fromiter(d.keys(), np.int64, len(d)); cnt = np.fromiter(d.values(), np.float64, len(d))
        self.ov.cur = (tok, cnt.astype(np.int64))
        x = self.enc.encode(int(row))
        self.ov.cur = None
        return x

    def pool_rows(self, plaque=True, min_tax=8):
        t = self.task
        m = np.ones(len(t), bool)
        if plaque:
            m &= t.body_site.isin(PLAQUE).to_numpy()
        m &= np.array([len(self.cnts[int(r)]) >= min_tax for r in t.row])
        return t[m].reset_index(drop=True)


@torch.no_grad()
def masked_mean_dist(cx, model, xs, protect, seeds, chunk=64):
    """每个输入：菌分 G_ROT 组轮流换成 [MASK]（protect 那个 token 不遮），所有被遮位置上的预测分布取平均。
    分组只由 (seed, token) 决定，所以同一个样本插入前后的分组一样。返回 [len(xs), 菌的个数]。"""
    dev, V = cx.dev, cx.C.V
    out = np.zeros((len(xs), len(cx.taxa)), np.float32)
    for s in range(0, len(xs), chunk):
        items, owner, pos = [], [], []
        for k in range(s, min(s + chunk, len(xs))):
            x = xs[k]
            g = np.random.default_rng(int(seeds[k])).integers(0, G_ROT, V)
            tp = np.where(x["is_tax"])[0]
            ids = x["id"][tp]
            for gg in range(G_ROT):
                sel = tp[(g[ids] == gg) & (ids != protect[k]) & (cx.C.is_species[ids] | (not cx.sp_only))]
                if len(sel) == 0 or len(sel) == len(tp):
                    continue
                y = dict(x, id=x["id"].copy()); y["id"][sel] = cx.enc.mask_id
                owner += [k - s] * len(sel); pos += [(len(items), int(p)) for p in sel]
                items.append(y)
        if not items:
            continue
        b = {k_: v.to(dev) for k_, v in collate(items).items()}
        lg = model.tok_head(model(b)).float()
        bi, ti = (torch.as_tensor(a, device=dev) for a in zip(*pos))
        p = lg[bi, ti][:, cx.taxa_t].masked_fill(~cx.tgt_t, float("-inf")).softmax(-1)
        ow = torch.as_tensor(owner, device=dev)
        acc = torch.zeros((min(chunk, len(xs) - s), len(cx.taxa)), device=dev).index_add_(0, ow, p)
        n = torch.zeros(acc.shape[0], device=dev).index_add_(0, ow, torch.ones(len(ow), device=dev))
        out[s:s + acc.shape[0]] = (acc / n.clamp(min=1)[:, None]).cpu().numpy()
    return out


def add_effect(cx, model, P, base, i_tok, rel, n_max, seed=0):
    """把菌 i 插进没有它的样本（读数 = 它出现时的中位相对丰度 × 样本总读数），
    返回各菌 log 平均预测概率的变化（样本间取平均）和用到的样本数。"""
    C = cx.C
    rows = [int(r) for r in P.row if i_tok not in cx.cnts[int(r)]]
    rows = [r for r in rows if (m := C.resolvable.get(cx.enc.regions[r])) is None or m[i_tok]]   # 这个扩增区分不出 i 的样本不用
    if len(rows) > n_max:
        rows = sorted(np.random.default_rng(seed + i_tok).choice(rows, n_max, replace=False).tolist())
    xs, keep = [], []
    for r in rows:
        d = dict(cx.cnts[r]); d[i_tok] = max(2, round(rel * sum(d.values())))
        x = cx.encode(r, d)
        if (x["id"] == i_tok).any():                    # 被长度截断掉的不用
            xs.append(x); keep.append(r)
    if len(xs) < 20:
        return None, len(xs)
    s1 = masked_mean_dist(cx, model, xs, [i_tok] * len(xs), keep)
    s0 = np.stack([base[r] for r in keep])
    return (np.log(s1 + 1e-6) - np.log(s0 + 1e-6)).mean(0), len(xs)


def base_dist(cx, model, P):
    rows = [int(r) for r in P.row]
    xs = [cx.encode(r, cx.cnts[r]) for r in rows]
    s = masked_mean_dist(cx, model, xs, [-1] * len(xs), rows)
    return dict(zip(rows, s))


def cooc(cx, rows_presence, i_toks):
    """简单共现对照：log [ P(j 在 | i 在) / P(j 在 | i 不在) ]（加 1 平滑）和 phi 系数。行 = i，列 = 所有菌。"""
    Pm = rows_presence
    n = Pm.shape[0]
    nj = np.asarray(Pm.sum(0)).ravel()
    co = np.asarray((Pm[:, i_toks].T @ Pm).todense(), float)          # [len(i), V]
    ni = nj[i_toks][:, None]
    lr = np.log((co + 1) / (ni + 2)) - np.log((nj[None, :] - co + 1) / (n - ni + 2))
    phi = (n * co - ni * nj[None, :]) / np.sqrt(np.maximum(ni * (n - ni) * nj[None, :] * (n - nj[None, :]), 1e-12))
    return lr[:, cx.taxa], phi[:, cx.taxa]


def presence_corpus(cx):
    C = cx.C
    R = C.runs
    rows = np.where(((R.qc == 1) & (R.split == "train")).to_numpy())[0]
    ri, ci = [], []
    for k, r in enumerate(rows):
        t = np.unique(C.tok[C.offsets[r]:C.offsets[r + 1]])
        ri.append(np.full(len(t), k)); ci.append(t)
    ri, ci = np.concatenate(ri), np.concatenate(ci)
    return sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(len(rows), C.V))


def presence_pool(cx, P):
    ri, ci = [], []
    for k, r in enumerate(P.row):
        t = np.fromiter(cx.cnts[int(r)].keys(), np.int64)
        ri.append(np.full(len(t), k)); ci.append(t)
    ri, ci = np.concatenate(ri), np.concatenate(ci)
    return sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(len(P), cx.C.V))


def rel_median(cx, P, i_tok):
    v = [d[i_tok] / sum(d.values()) for r in P.row if i_tok in (d := cx.cnts[int(r)])]
    return (float(np.median(v)) if v else None), len(v)


# ---------------------------------------------------------------- b
def panel_b(cx):
    P = cx.pool_rows()
    H = P[P.y == 0].reset_index(drop=True)              # 健康的菌斑样本
    prev = np.asarray(presence_pool(cx, P).mean(0)).ravel()[cx.taxa]
    ok = prev >= 0.02
    Pc = presence_corpus(cx)
    out = {"n_pool": int(len(P)), "n_healthy": int(len(H)), "sites": P.body_site.value_counts().to_dict(),
           "n_taxa_scored": int(ok.sum()), "note": "delta = change in log mean predicted probability at masked positions "
           "after inserting the seed into healthy plaque samples that lack it; taxa with pool prevalence >= 2%", "seeds": {}}
    for mname, model in (("oralfm", cx.model), ("untrained", cx.unt)):
        base = base_dist(cx, model, H)
        for sname in SEEDS_B:
            it = cx.mk_main[sname]
            rel, n_with = rel_median(cx, P, it)
            d, n = add_effect(cx, model, H, base, it, rel, 10 ** 9)
            if d is None:
                print(f"b {mname} {sname}: too few samples ({n})", flush=True); continue
            lr_c, _ = cooc(cx, Pc, [it]); lr_p, _ = cooc(cx, presence_pool(cx, P), [it])
            m = ok & (cx.taxa != it)
            role, grp = cx.role_of[cx.taxa], cx.grp_of[cx.taxa]
            path, heal = m & (role == "pathogen"), m & (role == "health")
            o = np.argsort(-np.where(m, d, -np.inf))
            o = o[:int(m.sum())]
            lst = lambda idx: [dict(name=cx.name[cx.taxa[k]], delta=float(d[k]), group=grp[k], prev=float(prev[k]),
                                    cooc_corpus=float(lr_c[0, k])) for k in idx]
            res = dict(n_samples=int(n), insert_rel_abund=rel, n_pool_with_seed=int(n_with),
                       auc_pathogen_vs_rest=auc(d[path], d[m & ~path]), auc_health_vs_rest_neg=auc(-d[heal], -d[m & ~heal]),
                       auc_pathogen_vs_health=auc(d[path], d[heal]),
                       cooc_corpus_auc_pathogen_vs_rest=auc(lr_c[0][path], lr_c[0][m & ~path]),
                       cooc_corpus_auc_pathogen_vs_health=auc(lr_c[0][path], lr_c[0][heal]),
                       cooc_pool_auc_pathogen_vs_rest=auc(lr_p[0][path], lr_p[0][m & ~path]),
                       cooc_pool_auc_pathogen_vs_health=auc(lr_p[0][path], lr_p[0][heal]),
                       spearman_vs_cooc_corpus=float(spearmanr(d[m], lr_c[0][m])[0]),
                       spearman_vs_cooc_pool=float(spearmanr(d[m], lr_p[0][m])[0]),
                       top_up=lst(o[:15]), top_down=lst(o[::-1][:15]),
                       markers=lst([k for k in o if grp[k] != ""]))
            out["seeds"].setdefault(sname, {})[mname] = res
            print(f"b {mname:9s} +{sname:26s} n {n:4d}  pathogen vs rest {res['auc_pathogen_vs_rest']:.3f} "
                  f"(cooc corpus {res['cooc_corpus_auc_pathogen_vs_rest']:.3f}, pool {res['cooc_pool_auc_pathogen_vs_rest']:.3f})  "
                  f"pathogen vs health {res['auc_pathogen_vs_health']:.3f} "
                  f"(cooc {res['cooc_corpus_auc_pathogen_vs_health']:.3f}, {res['cooc_pool_auc_pathogen_vs_health']:.3f})  "
                  f"rho vs cooc {res['spearman_vs_cooc_corpus']:.2f}", flush=True)
            if mname == "oralfm":
                print("   up:  ", "; ".join(f"{x['name']}[{x['group']}] {x['delta']:+.2f}" for x in res["top_up"][:10]), flush=True)
                print("   down:", "; ".join(f"{x['name']}[{x['group']}] {x['delta']:+.2f}" for x in res["top_down"][:10]), flush=True)
    dump(out, "b.json")


# ---------------------------------------------------------------- c
def pair_stats(S, grp, role):
    """S 对称化后的 N×N 矩阵；三种问法各给一个 AUROC：同一复合体 vs 不同复合体；同一阵营（致病 / 健康）vs 不同阵营。"""
    S = (S + S.T) / 2
    n = len(grp); iu = np.triu_indices(n, 1)
    v = S[iu]; fin = np.isfinite(v)
    gi, gj, ri, rj = grp[iu[0]], grp[iu[1]], role[iu[0]], role[iu[1]]
    cplx = np.isin(gi, list(COMPLEX)) & np.isin(gj, list(COMPLEX)) & fin
    side = lambda g: np.where(np.isin(g, list(DISEASE_G)), 1, np.where(np.isin(g, list(HEALTH_G)), -1, 0))
    si, sj = side(gi), side(gj)
    blk = (si != 0) & (sj != 0) & fin
    rs = lambda r: np.where(r == "pathogen", 1, np.where(r == "health", -1, 0))
    ei, ej = rs(ri), rs(rj)
    ext = (ei != 0) & (ej != 0) & fin
    return dict(same_complex_vs_diff=auc(v[cplx & (gi == gj)], v[cplx & (gi != gj)]),
                n_same_complex=int((cplx & (gi == gj)).sum()), n_diff_complex=int((cplx & (gi != gj)).sum()),
                same_side_vs_cross=auc(v[blk & (si == sj)], v[blk & (si != sj)]),
                same_side_vs_cross_with_review=auc(v[ext & (ei == ej)], v[ext & (ei != ej)]),
                n_pairs_with_review=int(ext.sum()))


@torch.no_grad()
def removal_matrix(cx, model, P, toks):
    """I[i, j] = log p(j | 其余) - log p(j | 其余去掉 i)：j 被遮住，看有没有 i 对猜出 j 的帮助。只用两者都在的样本。"""
    dev = cx.dev
    idx = {t: k for k, t in enumerate(toks)}
    S = np.zeros((len(toks), len(toks))); N = np.zeros_like(S)
    rows = [int(r) for r in P.row]
    if len(rows) > N_RM:
        rows = sorted(np.random.default_rng(0).choice(rows, N_RM, replace=False).tolist())

    def run(items, pos, tgt):
        out = []
        for s in range(0, len(items), 256):
            b = {k: v.to(dev) for k, v in collate(items[s:s + 256]).items()}
            lg = model.tok_head(model(b)).float()
            n = len(items[s:s + 256])
            p = lg[torch.arange(n, device=dev), torch.as_tensor(pos[s:s + 256], device=dev)][:, cx.taxa_t].log_softmax(-1)
            out.append(p[torch.arange(n, device=dev), torch.as_tensor(cx.col[tgt[s:s + 256]], device=dev)].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def masked(x, j):
        p = int(np.where(x["id"] == j)[0][0])
        y = dict(x, id=x["id"].copy()); y["id"][p] = cx.enc.mask_id
        return y, p

    for r in rows:
        d = cx.cnts[r]
        x0 = cx.encode(r, d)
        vis = [t for t in toks if (x0["id"] == t).any()]
        if len(vis) < 2:
            continue
        items, pos, tgt, key = [], [], [], []
        for j in vis:
            y, p = masked(x0, j); items.append(y); pos.append(p); tgt.append(j); key.append((-1, j))
        for i in vis:
            di = dict(d); del di[i]
            xi = cx.encode(r, di)
            for j in vis:
                if j != i and (xi["id"] == j).any():
                    y, p = masked(xi, j); items.append(y); pos.append(p); tgt.append(j); key.append((i, j))
        lp = run(items, pos, np.array(tgt))
        b0 = {j: v for (i, j), v in zip(key, lp) if i == -1}
        for (i, j), v in zip(key, lp):
            if i != -1:
                S[idx[i], idx[j]] += b0[j] - v; N[idx[i], idx[j]] += 1
    return np.where(N >= 20, S / np.maximum(N, 1), np.nan), N, len(rows)


def panel_c(cx):
    P = cx.pool_rows()
    names = [n for n in cx.M.name]
    toks = np.array([cx.mk_main[n] for n in names])
    grp, role = cx.M.group.to_numpy(), cx.M.role.to_numpy()
    cols = cx.col[toks]
    out = {"n_pool": int(len(P)), "names": names, "group": grp.tolist(), "role": role.tolist(),
           "note": "add = insert i, read the change of j (pool: all plaque samples of the perio task, labels not used); "
                   "remove = delete i, read the loss in log p of masked j", "res": {}, "n_add": {}, "skipped_add": []}
    mats = {}
    Pc, Pp = presence_corpus(cx), presence_pool(cx, P)
    for tag, Pm in (("cooc_corpus", Pc), ("cooc_pool", Pp)):
        lr, phi = cooc(cx, Pm, toks)
        mats[f"{tag}_logratio"], mats[f"{tag}_phi"] = lr[:, cols], phi[:, cols]
    for mname, model in (("oralfm", cx.model), ("untrained", cx.unt)):
        t0 = time.time()
        base = base_dist(cx, model, P)
        A = np.full((len(toks), len(toks)), np.nan)
        for k, it in enumerate(toks):
            rel, nw = rel_median(cx, P, int(it))
            if rel is None or nw < 10:
                out["skipped_add"].append(names[k]); continue
            d, n = add_effect(cx, model, P, base, int(it), rel, N_ADD)
            if d is None:
                out["skipped_add"].append(names[k]); continue
            A[k] = d[cols]; out["n_add"][names[k]] = int(n)
        np.fill_diagonal(A, np.nan)
        mats[f"{mname}_add"] = A
        print(f"c {mname} add matrix done in {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        R, N, nr = removal_matrix(cx, model, P, toks.tolist())
        np.fill_diagonal(R, np.nan)
        mats[f"{mname}_remove"], mats[f"{mname}_remove_n"] = R, N
        out["n_remove_samples"] = nr
        print(f"c {mname} removal matrix done in {time.time() - t0:.0f}s", flush=True)
    for k, S in mats.items():
        if k.endswith("_n"):
            continue
        S = S.copy(); np.fill_diagonal(S, np.nan)
        out["res"][k] = pair_stats(S, grp, role)
        r = out["res"][k]
        f = lambda v: "  nan" if v is None else f"{v:.3f}"
        print(f"c {k:22s} same complex vs different {f(r['same_complex_vs_diff'])} ({r['n_same_complex']} / {r['n_diff_complex']} pairs)  "
              f"same side vs cross {f(r['same_side_vs_cross'])}  with review taxa {f(r['same_side_vs_cross_with_review'])}", flush=True)
    np.savez_compressed(OUT / "c_mats.npz", names=np.array(names), group=grp.astype(str), role=role.astype(str), **mats)
    dump(out, "c.json")


# ---------------------------------------------------------------- d
@torch.no_grad()
def embed_items(cx, model, items, batch=256):
    out = []
    for s in range(0, len(items), batch):
        b = {k: v.to(cx.dev) for k, v in collate(items[s:s + batch]).items()}
        out.append(model.pool(model(b), b)["mean"].float().cpu().numpy())
    return np.concatenate(out)


def fold_probes(X, y, g, fold):
    """每一折一个探针（和 benchmark 一样：标准化 + 逻辑回归，C 在训练折内部按研究分组选）。返回每折的 (w / sigma)。"""
    W = {}
    for f in np.unique(fold):
        tr = np.where(fold != f)[0]
        Cb = max(probe.GRID["cls"], key=lambda c: probe.score_inner(X[tr], y[tr], g[tr], "lr", "bin", c))
        sc = StandardScaler().fit(X[tr])
        m = probe.make_model("lr", "bin", Cb).fit(sc.transform(X[tr]), y[tr])
        W[f] = (m.coef_[0] / sc.scale_, sc.mean_, float(m.intercept_[0]))
    return W


def oof_auc(X, y, fold, W):
    p = np.zeros(len(y))
    for f, (w, mu, b) in W.items():
        m = fold == f
        p[m] = (X[m] - mu) @ w + b
    return float(roc_auc_score(y, p))


def summarise(cx, vals, toks_all, study, tag):
    """vals：每个 (样本, 菌) 一行的得分变化。按菌汇总：先在研究内平均，再在研究间平均（主口径）。"""
    D = pd.DataFrame(vals, columns=["s", "tok", "v"])
    D["study"] = study[D.s.astype(int).to_numpy()]
    a = D.groupby("tok").agg(n=("v", "size"), n_study=("study", "nunique"), mean=("v", "mean"))
    a["score"] = D.groupby(["tok", "study"]).v.mean().groupby("tok").mean()
    a = a[(a.n >= 30) & (a.n_study >= 3)]
    a["name"] = cx.name[a.index.to_numpy()]
    a["group"], a["role"] = cx.grp_of[a.index.to_numpy()], cx.role_of[a.index.to_numpy()]
    return a.sort_values("score", ascending=False)


def d_stats(a):
    path, heal = (a.role == "pathogen").to_numpy(), (a.role == "health").to_numpy()
    s = a.score.to_numpy()
    lst = lambda q: [dict(name=r.name_, score=float(r.score), n=int(r.n), n_study=int(r.n_study), group=r.group)
                     for r in q.rename(columns={"name": "name_"}).itertuples()]
    return dict(n_taxa=int(len(a)), n_pathogen=int(path.sum()), n_health=int(heal.sum()),
                auc_pathogen_vs_rest=auc(s[path], s[~path]), auc_health_vs_rest_neg=auc(-s[heal], -s[~heal]),
                auc_pathogen_vs_health=auc(s[path], s[heal]),
                pathogen_positive_share=float((s[path] > 0).mean()), health_negative_share=float((s[heal] < 0).mean()),
                top_perio=lst(a.head(20)), top_health=lst(a.tail(20).iloc[::-1]), markers=lst(a[a.group != ""]))


def panel_d(cx):
    T = cx.task
    y, g, fold, study = T.y.to_numpy().astype(int), T.split_group.to_numpy(), T.fold_grp.to_numpy(), T.study.to_numpy()
    runs = [l.strip() for l in open(BD16 / "feat/runs.txt") if l.strip()]
    bi = pd.Series(np.arange(len(runs)), index=runs).reindex(T.run).to_numpy()
    out = {"n_runs": int(len(T)), "n_studies": int(T.study.nunique()),
           "note": "score = probe logit of the sample minus the logit after deleting the taxon (positive = pushes towards "
                   "periodontitis); out-of-fold probes (study-grouped 5-fold); per taxon: mean within study, then across "
                   "studies; taxa present in >= 30 runs and >= 3 studies", "res": {}}
    tabs = {}
    for mname, model, emb in (("oralfm", cx.best, "fm_hyb_sel_mean"), ("untrained", cx.unt_b, "fm_hyb_untrained_mean")):
        t0 = time.time()
        X = np.load(B16 / f"emb/{emb}.npy").astype(np.float64)[bi]
        W = fold_probes(X, y, g, fold)
        vals, diff = [], 0.0
        for s, r in enumerate(T.row):
            d = cx.cnts[int(r)]
            x0 = cx.encode(r, d)
            toks = x0["id"][x0["is_tax"]]
            items = [x0]
            for t in toks:
                di = dict(d); del di[int(t)]
                items.append(cx.encode(r, di))
            E = embed_items(cx, model, items).astype(np.float64)
            diff = max(diff, float(np.abs(E[0] - X[s]).max()))
            w = W[fold[s]][0]
            v = (E[0] - E[1:]) @ w
            vals += [(s, int(t), float(a)) for t, a in zip(toks, v)]
        a = summarise(cx, vals, None, study, mname)
        tabs[mname] = a
        out["res"][mname] = dict(d_stats(a), probe_oof_auroc=oof_auc(X, y, fold, W), max_abs_diff_vs_bench_emb=diff)
        print(f"d {mname} done in {time.time() - t0:.0f}s; max |emb - bench emb| {diff:.4f}", flush=True)
    # 种级 CLR + 同一个探针；"去掉一个菌" = 把它的读数改成 0 再重算 CLR
    taxa = cx.taxa
    Xc = np.zeros((len(T), len(taxa)))
    for s, r in enumerate(T.row):
        d = cx.cnts[int(r)]
        k_, v_ = np.fromiter(d.keys(), np.int64), np.fromiter(d.values(), float)
        Xc[s, cx.col[k_[cx.C.is_taxon[k_]]]] = v_[cx.C.is_taxon[k_]]
    keep = (Xc > 0).mean(0) >= 0.001
    L = np.log(Xc + 0.5); Z = (L - L.mean(1, keepdims=True))[:, keep]
    W = fold_probes(Z, y, g, fold)
    kidx = -np.ones(len(taxa), np.int64); kidx[keep] = np.arange(keep.sum())
    vals = []
    for s in range(len(T)):
        w = W[fold[s]][0]
        cs = np.where(Xc[s] > 0)[0]
        delta = np.log(0.5) - np.log(Xc[s, cs] + 0.5)                   # 这个菌的 log 读数的变化（负数）
        wj = np.where(kidx[cs] >= 0, w[np.maximum(kidx[cs], 0)], 0.0)
        v = delta / len(taxa) * w.sum() - delta * wj                     # 原来的得分 - 去掉以后的得分
        vals += [(s, int(taxa[c]), float(a)) for c, a in zip(cs, v)]
    a = summarise(cx, vals, None, study, "clr")
    tabs["clr_species"] = a
    out["res"]["clr_species"] = dict(d_stats(a), probe_oof_auroc=oof_auc(Z, y, fold, W))
    j = tabs["oralfm"].join(tabs["clr_species"].score.rename("clr"), how="inner")
    out["spearman_oralfm_vs_clr"] = float(spearmanr(j.score, j.clr)[0]); out["n_shared_taxa"] = int(len(j))
    for k, a in tabs.items():
        a.to_csv(OUT / f"d_taxa_{k}.tsv", sep="\t")
        r = out["res"][k]
        print(f"d {k:12s} probe AUROC {r['probe_oof_auroc']:.3f}  taxa {r['n_taxa']} (pathogen {r['n_pathogen']}, health {r['n_health']})  "
              f"pathogen vs rest {r['auc_pathogen_vs_rest']:.3f}  health vs rest {r['auc_health_vs_rest_neg']:.3f}  "
              f"pathogen vs health {r['auc_pathogen_vs_health']:.3f}  pathogen>0 {r['pathogen_positive_share']:.2f}  "
              f"health<0 {r['health_negative_share']:.2f}", flush=True)
        print("   perio: ", "; ".join(f"{x['name']}[{x['group']}]" for x in r["top_perio"][:12]), flush=True)
        print("   health:", "; ".join(f"{x['name']}[{x['group']}]" for x in r["top_health"][:12]), flush=True)
    print(f"d spearman oralfm vs clr attribution {out['spearman_oralfm_vs_clr']:.3f} on {out['n_shared_taxa']} taxa", flush=True)
    dump(out, "d.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="b,c,d")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    cx = Ctx(dev)
    for p in a.only.split(","):
        t = time.time()
        {"b": panel_b, "c": panel_c, "d": panel_d}[p](cx)
        print(f"{p} done in {time.time() - t:.0f}s", flush=True)
    print("DONE_INTERP_REHEARSAL", flush=True)


if __name__ == "__main__":
    main()

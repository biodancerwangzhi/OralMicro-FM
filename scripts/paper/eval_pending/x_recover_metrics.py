"""探究实验（不是正式图）：图 3b 的遮盖恢复换三种样本级指标，看数值范围。只算我们的模型和简单对照，不算 MGM / Waypoint。

两种遮法：
  random  和图 3b 一样，随机遮掉一部分菌（f03_pretrain_run.make_items，同一套随机数）
  prefix  只留丰度最高的前 X%，后面的全遮
被遮位置一律换成 [MASK]，排第几名的信息还在（和图 3b 一样）。

每个样本的打分：每个候选菌（没被看到的 taxon token）一个分数。
  模型 / 未训练 / 按排名位置猜：每个被遮位置一个分布（只在 taxon token 上重新归一），各位置相加
  按出现率猜：训练样本里含这个菌的比例，所有样本一样
  kNN：训练样本里和可见菌最像的 50 个样本（余弦，0/1 出现），含这个菌的加权比例
  按位置 kNN：同样 50 个近邻，每个被遮位置看近邻在同一名次上是什么菌（加权计数），
     再混入 KNN_POS_MIX 份 kNN 出现分布（近邻在这个名次上没有菌时也有分）；和模型一样每个位置一个分布
三种指标（每个样本一个数，再取均值和中位数）：
  A  AUROC：候选里被遮的菌排在没出现的菌前面的概率（随机 0.5）
  B  Bray-Curtis 相似度：用被遮位置的真实读数把预测分摊到各菌，和真实组成比；
     hidden = 只比被遮那部分，full = 加上可见部分一起比（MGM 那种"补全后像不像"，可见多时天然很高）
  C  top-k 命中：k = 被遮的菌数，前 k 个候选里有多少是被遮的菌（随机 ≈ k / 候选数）
token 级（种 + 属级 token）和属级（按属合并，已经看到的属不算候选）各算一遍。

usage (LAN, fm-bench):
  python scripts/paper/eval_pending/x_recover_metrics.py [--run DIR] [--tag NAME] [--device cuda]
输出 runs_paper/x_recover/<tag>.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
sys.path.insert(0, str(HERE.parent))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
import f03_pretrain_run as F3  # noqa: E402

KNN = 50
KNN_POS_MIX = 0.1
SCORERS = ("model", "untrained", "rank_prior", "frequency", "knn", "knn_pos")


def run_counts(C, enc, r):
    """token -> 读数，和 encode 在评测时（rng=None）的合并方式一样。"""
    tok, cnt = C.run_tokens(r)
    tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
    if enc.region_filter:
        m = C.resolvable.get(enc.regions[r])
        if m is not None:
            bad = C.is_species[tok] & ~m[tok]
            tok = np.where(bad, C.to_genus[tok], tok)
    u, inv = np.unique(tok, return_inverse=True)
    return dict(zip(u.tolist(), np.bincount(inv, weights=cnt).tolist()))


def prefix_items(enc, rows, hidden):
    items, meta = [], []
    for r in rows:
        x0 = enc.encode(int(r))
        n_tax = int(x0["is_tax"].sum())
        pref = int(np.argmax(x0["is_tax"]))
        nh = min(n_tax - 1, max(1, int(round(hidden * n_tax))))
        sel = np.arange(pref + n_tax - nh, pref + n_tax)
        x = dict(x0, tok_y=np.full(len(x0["id"]), -100, np.int64))
        x["tok_y"][sel] = x0["id"][sel]
        x["id"] = x0["id"].copy()
        x["id"][sel] = enc.mask_id
        meta.append(dict(sel=sel, true=x0["id"][sel], tpos=sel - pref, rank=(sel - pref) / max(n_tax, 1)))
        items.append(x)
    return items, meta


@torch.no_grad()
def position_probs(model, items, meta, dev, taxa, batch=128):
    out = []
    for s in range(0, len(items), batch):
        b = {k: v.to(dev) for k, v in collate(items[s:s + batch]).items()}
        lg = model.tok_head(model(b)).float()
        for j, m in enumerate(meta[s:s + batch]):
            out.append(lg[j, torch.as_tensor(m["sel"], device=dev)][:, taxa].softmax(-1).cpu().numpy())
    return out


def auroc(score, pos):
    r = rankdata(score)
    n1 = pos.sum(); n0 = len(pos) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def summarize(v):
    v = np.asarray([float(x) for x in v if x is not None and np.isfinite(x)])
    if not len(v):
        return None
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--tag", default="hybrid_selected")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    run = Path(a.run) if a.run else Path(json.load(open(ROOT / "runs_paper/gs_hybrid/selected.json"))["run"])
    P = F3.G["recover"]
    model, enc, args, C, _ = PL.load(run, dev=a.device)
    un = PL.load(run, C=C, trained=False, seed=F3.G["untrained"]["seed"], dev=a.device)[0]

    taxa = np.where(C.is_taxon)[0]                       # 候选只在 taxon token 里
    col = -np.ones(C.V, np.int64); col[taxa] = np.arange(len(taxa))
    gof = C.to_genus[taxa]                               # 每个 taxon 列的属（属级 token 指向自己）
    gu, gcol = np.unique(gof, return_inverse=True)       # 属级的列
    NG = len(gu)

    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    va = np.where(ok & (split == "val"))[0]
    n_tax = np.array([int(enc.encode(int(r))["is_tax"].sum()) for r in va])
    va = va[n_tax >= 2]
    tr = np.where(ok & (split == "train"))[0]
    tr = np.random.default_rng(P["seed"]).choice(tr, min(P["prior_runs"], len(tr)), replace=False)
    prior = F3.rank_prior(C, enc, tr, args.max_len, P["prior_alpha"])[:, taxa]
    prior = prior / prior.sum(1, keepdims=True)
    Ptr = np.zeros((len(tr), len(taxa)), np.float32)     # 训练样本的 0/1 出现（编码后进模型的那些 token）
    seqs = []                                            # 训练样本按名次排的 taxon 列号
    for i, r in enumerate(tr):
        x = enc.encode(int(r))
        c = col[x["id"][x["is_tax"]]]
        Ptr[i, c] = 1
        seqs.append(c)
    Trank = -np.ones((len(tr), max(map(len, seqs))), np.int64)
    for i, c in enumerate(seqs):
        Trank[i, :len(c)] = c
    freq = Ptr.mean(0)
    Ptr_n = Ptr / np.maximum(np.linalg.norm(Ptr, axis=1, keepdims=True), 1e-12)
    print(f"{len(va)} val runs, {len(tr)} train runs for priors / kNN, {len(taxa)} taxa, {NG} genera "
          f"({time.time() - t0:.0f}s)", flush=True)

    cnts = [run_counts(C, enc, int(r)) for r in va]
    R = dict(run=str(run), tax=args.tax, written=time.strftime("%Y-%m-%d %H:%M"), exploratory=True,
             n_val_runs=int(len(va)), n_train_runs=int(len(tr)), n_taxa=int(len(taxa)), n_genera=int(NG),
             knn=KNN, schemes={})
    for scheme in ("random", "prefix"):
        R["schemes"][scheme] = []
        for h in P["hidden"]:
            items, meta = (F3.make_items(enc, va, h, P["seed"]) if scheme == "random"
                           else prefix_items(enc, va, h))
            probs = {"model": position_probs(model, items, meta, a.device, taxa),
                     "untrained": position_probs(un, items, meta, a.device, taxa)}
            # kNN：可见菌的 0/1 向量和训练样本比
            Q = np.zeros((len(va), len(taxa)), np.float32)
            for i, (x, m) in enumerate(zip(items, meta)):
                vis = np.setdiff1d(np.where(x["is_tax"])[0], m["sel"])
                Q[i, col[x["id"][vis]]] = 1
            S = (Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)) @ Ptr_n.T
            nb = np.argpartition(-S, KNN, axis=1)[:, :KNN]
            w = np.take_along_axis(S, nb, 1)
            knn = (w[:, :, None] * Ptr[nb]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-12)
            kp = []                                      # 按位置 kNN：每个被遮位置一个分布
            for i, m in enumerate(meta):
                tp = np.minimum(m["tpos"], Trank.shape[1] - 1)
                ids = Trank[nb[i]][:, tp]                # (近邻, 被遮位置)
                pp = np.zeros((len(tp), len(taxa)))
                jj, kk = np.nonzero(ids >= 0)
                np.add.at(pp, (kk, ids[jj, kk]), w[i, jj])
                pp = pp / np.maximum(pp.sum(1, keepdims=True), 1e-12)
                kd = knn[i] / max(knn[i].sum(), 1e-12)
                pp = (1 - KNN_POS_MIX) * pp + KNN_POS_MIX * kd
                kp.append(pp / pp.sum(1, keepdims=True))
            probs["knn_pos"] = kp

            acc = {s: {k: [] for k in ("A_tok", "A_gen", "C_tok", "C_gen", "B_hid_tok", "B_full_tok",
                                       "B_hid_gen", "B_full_gen", "top10_pos")} for s in SCORERS}
            n_bc_skip = 0
            for i, m in enumerate(meta):
                vis_c = np.where(Q[i] > 0)[0]
                hid_c = col[m["true"]]
                cmap = cnts[i]
                vis_tok, hid_tok = taxa[vis_c], m["true"]
                try:
                    vcnt = np.array([cmap[int(t)] for t in vis_tok]); hcnt = np.array([cmap[int(t)] for t in hid_tok])
                except KeyError:
                    vcnt = hcnt = None; n_bc_skip += 1
                cand = np.ones(len(taxa), bool); cand[vis_c] = False
                pos = np.zeros(len(taxa), bool); pos[hid_c] = True
                vis_g = np.unique(gcol[vis_c])
                cand_g = np.ones(NG, bool); cand_g[vis_g] = False
                pos_g = np.zeros(NG, bool); pos_g[gcol[hid_c]] = True; pos_g &= cand_g
                truth_tok = np.zeros(len(taxa))
                if hcnt is not None:
                    np.add.at(truth_tok, hid_c, hcnt)
                    vis_tok_v = np.zeros(len(taxa)); np.add.at(vis_tok_v, vis_c, vcnt)
                for s in SCORERS:
                    if s in probs or s == "rank_prior":
                        pp = probs[s][i] if s in probs else prior[np.minimum(m["tpos"], len(prior) - 1)]
                        sc = pp.sum(0)
                        pt = pp[np.arange(len(hid_c)), hid_c]
                        acc[s]["top10_pos"].extend(((pp > pt[:, None]).sum(1) < 10).tolist())
                        pred = (hcnt[:, None] * pp).sum(0) if hcnt is not None else None
                    else:
                        sc = freq.copy() if s == "frequency" else knn[i].copy()
                        pred = None
                        if hcnt is not None:
                            z = np.where(cand, sc, 0)
                            pred = z / max(z.sum(), 1e-12) * hcnt.sum()
                    # A、C：token 级
                    if pos[cand].any() and (~pos[cand]).any():
                        acc[s]["A_tok"].append(auroc(sc[cand], pos[cand]))
                        k = int(pos.sum())
                        top = np.argsort(-np.where(cand, sc, -np.inf))[:k]
                        acc[s]["C_tok"].append(pos[top].mean())
                    # A、C：属级
                    sg = np.bincount(gcol, weights=sc, minlength=NG)
                    if pos_g.any() and (~pos_g[cand_g]).any():
                        acc[s]["A_gen"].append(auroc(sg[cand_g], pos_g[cand_g]))
                        k = int(pos_g.sum())
                        top = np.argsort(-np.where(cand_g, sg, -np.inf))[:k]
                        acc[s]["C_gen"].append(pos_g[top].mean())
                    # B：Bray-Curtis 相似度（预测和真实被遮部分的总读数相同）
                    if pred is not None:
                        H, Vs = hcnt.sum(), vcnt.sum()
                        inter = np.minimum(pred, truth_tok).sum()
                        acc[s]["B_hid_tok"].append(inter / H)
                        acc[s]["B_full_tok"].append((inter + Vs) / (H + Vs))
                        pg = np.bincount(gcol, weights=pred, minlength=NG)
                        tg = np.bincount(gcol, weights=truth_tok, minlength=NG)
                        vg = np.bincount(gcol, weights=vis_tok_v, minlength=NG)
                        ig = np.minimum(pg, tg).sum()
                        acc[s]["B_hid_gen"].append(ig / H)
                        acc[s]["B_full_gen"].append(np.minimum(pg + vg, tg + vg).sum() / (H + Vs))
            row = dict(hidden=h, visible=round(1 - h, 2), n_bc_skipped=n_bc_skip,
                       random_C_tok=summarize([len(m["true"]) / (len(taxa) - int((Q[i] > 0).sum()))
                                               for i, m in enumerate(meta)]),
                       by_scorer={s: {k: summarize(v) for k, v in d.items()} for s, d in acc.items()})
            R["schemes"][scheme].append(row)
            print(f"[{scheme} visible {1 - h:.2f}]", flush=True)
            for s in SCORERS:
                d = row["by_scorer"][s]
                f = lambda k: f"{d[k]['mean']:.3f}" if d[k] else "  -  "
                print(f"  {s:11s} A tok {f('A_tok')} gen {f('A_gen')} | C tok {f('C_tok')} gen {f('C_gen')} | "
                      f"B hid tok {f('B_hid_tok')} gen {f('B_hid_gen')} full tok {f('B_full_tok')} gen {f('B_full_gen')}"
                      f" | top10/pos {f('top10_pos')}", flush=True)
    p = ROOT / "runs_paper/x_recover" / f"{a.tag}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(p, "w"), indent=1, default=float)
    print(f"wrote {p} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

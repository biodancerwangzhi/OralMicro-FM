"""图 3（预训练学到了什么）的运行脚本：按 f03_pretrain_grid.json 算出图里的全部数字。

在 LAN 上运行（环境 fm-bench），在哪个目录下执行都可以：
  python f03_pretrain_run.py list       # 每一步有没有结果
  python f03_pretrain_run.py run        # 依次算：损失曲线 -> 遮盖恢复（top-10、Bray-Curtis） -> 嵌入 -> 部位聚类 -> 丰度读出（属、种）
  python f03_pretrain_run.py collect    # 汇总成 OUT/f03_pretrain_results.json（画图脚本只读它和 t-SNE 坐标）

模型只有一个来源：网格搜索选定的那一格（runs_paper/gs_spf/selected.json）。
选定之前想试跑流程，加 --standin RUN_DIR；这时结果写到 runs_paper/f03_standin/，并标记为替身，不是正式结果。
每一步都会跳过已经存在的结果，所以中断后直接重新执行 `run` 就能接着跑。
这个脚本不训练任何模型，也不读旧的 runs/ 目录。
"""
import argparse, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, CORE, collate  # noqa: E402

G = json.load(open(HERE / "f03_pretrain_grid.json"))    # 锁定的设计
PY = os.environ.get("PY", sys.executable)


def done(p, what):
    if p.exists():
        print(f"skip {what}: {p} exists", flush=True)
    return p.exists()


def dump(obj, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(p, "w"), indent=1)
    print("wrote", p, flush=True)


# ---------------------------------------------------------------- a 验证损失曲线
def curve_runs(run, standin):
    # 正式：网格搜索第二阶段的全部格子（promoted.json）；替身：四个已有的完整训练
    S = json.load(open(ROOT / G["curves"]["gridsearch"]))
    reuse = S["reuse"]["runs"]
    if standin:
        return {n: ROOT / r for n, r in reuse.items()}
    pro = json.load(open(ROOT / S["out"] / "promoted.json"))
    return {c["name"]: ROOT / reuse[c["name"]] if c["name"] in reuse else ROOT / S["out"] / "s2" / c["name"]
            for c in pro}


def curves(run, standin, OUT):
    p = OUT / "results/curves.json"
    if done(p, "curves"):
        return
    cells = []
    for name, r in curve_runs(run, standin).items():
        a = json.load(open(r / "args.json"))
        rows = [json.loads(l) for l in open(r / "metrics.jsonl") if l.strip()]
        m = re.search(r"([\d.]+)M params", (r / "train.log").read_text())
        cells.append({"name": name, "d": a["d"], "layers": a["layers"], "heads": a["heads"], "lr": a["lr"],
                      "mask_p": a["mask_p"], "params_M": float(m.group(1)) if m else None,
                      "selected": r.resolve() == run.resolve(),
                      "step": [x["step"] for x in rows], "val_loss": [x["val_tok"] for x in rows],
                      "val_acc": [x["val_acc"] for x in rows]})
    dump({"cells": cells}, p)


# ---------------------------------------------------------------- c 遮盖恢复（top-10；b 原来的画法移到补充材料）
def cand_pos(enc, x):
    """可以被遮的位置：一般是全部菌；模型只遮种（mask_sp）时只有种 token 的位置。"""
    c = np.where(x["is_tax"])[0]
    return c[enc.c.is_species[x["id"][c]]] if getattr(enc, "mask_sp", False) else c


def targets(enc, C):
    """模型要猜的 token：一般是全部菌；只遮种的模型只猜种。"""
    return np.where(C.is_species if getattr(enc, "mask_sp", False) else C.is_taxon)[0]


def usable(enc, rows):
    """至少 2 个菌（一个可见、一个被遮），而且至少有一个可以被遮的位置。返回（留下的行，菌不够的个数，没有种的个数）。"""
    n_tax, n_c = [], []
    for r in rows:
        x = enc.encode(int(r))
        n_tax.append(int(x["is_tax"].sum())); n_c.append(len(cand_pos(enc, x)))
    n_tax, n_c = np.array(n_tax), np.array(n_c)
    return rows[(n_tax >= 2) & (n_c >= 1)], int((n_tax < 2).sum()), int(((n_tax >= 2) & (n_c < 1)).sum())


def make_items(enc, rows, hidden, seed):
    """每个样本做一份遮盖视图；随机数种子只由样本决定，所以训练过的和未训练的模型看到同一份遮盖。"""
    items, meta = [], []
    for r in rows:
        rng = np.random.default_rng(seed * 1_000_003 + int(r))
        x0 = enc.encode(int(r))
        x = enc.mask_mlm(x0, rng, p=hidden)
        sel = np.where(x["tok_y"] != -100)[0]
        n_tax = int(x0["is_tax"].sum())
        if len(sel) >= n_tax:                           # 至少留一个菌可见
            keep = rng.choice(len(sel), 1)
            x["tok_y"][sel[keep]] = -100
            sel = np.delete(sel, keep)
        # 评测时被遮位置一律是 [MASK]：训练用的 80/10/10 规则里有 10% 原样保留，模型可以直接抄答案
        x["id"] = x0["id"].copy()
        x["id"][sel] = enc.mask_id
        pref = int(np.argmax(x0["is_tax"]))             # 菌的位置紧跟在前缀之后，连续排列
        cand = cand_pos(enc, x0)                        # 丰度名次在"可以被遮的位置"里算（只遮种时就是种里的名次）
        meta.append(dict(sel=sel, true=x0["id"][sel], tpos=sel - pref,
                         rank=np.searchsorted(cand, sel) / max(len(cand), 1)))
        items.append(x)
    return items, meta


def rank_prior(C, enc, rows, L, alpha):
    """P(菌 | 第几名)，在训练样本上数出来：不看其他菌、只凭排名位置能猜到什么程度。"""
    cnt = np.zeros((L, C.V))
    for r in rows:
        x = enc.encode(int(r))
        t = x["id"][x["is_tax"]]
        cnt[np.arange(len(t)), t] += 1
    uni = cnt.sum(0) + 1e-9
    P = cnt + alpha * uni / uni.sum()                   # 靠后的名次样本少，用整体频率兜底
    return P / P.sum(1, keepdims=True)


@torch.no_grad()
def score(model, items, meta, dev, tgt, prior=None, batch=128):
    """tgt = 要猜的 token 编号；每个预测都只在这些 token 上重新归一。"""
    top1, top10, ptrue, rank = [], [], [], []
    col = -np.ones(max(int(tgt.max()) + 1, 1), np.int64); col[tgt] = np.arange(len(tgt))
    for s in range(0, len(items), batch):
        if prior is None:
            b = {k: v.to(dev) for k, v in collate(items[s:s + batch]).items()}
            prob = model.tok_head(model(b)).float().softmax(-1).cpu().numpy()
        for j, m in enumerate(meta[s:s + batch]):
            q = (prior[m["tpos"]] if prior is not None else prob[j, m["sel"]])[:, tgt]    # [被遮的个数, 要猜的 token 数]
            q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
            true = col[m["true"]]
            pt = q[np.arange(len(true)), true]
            top1.append(q.argmax(1) == true)
            top10.append((q > pt[:, None]).sum(1) < 10)
            ptrue.append(pt)
            rank.append(m["rank"])
    top1, top10, ptrue, rank = (np.concatenate(v) for v in (top1, top10, ptrue, rank))
    terc = np.minimum((rank * 3).astype(int), 2)        # 0 = 样本里最多的三分之一
    return {"n_positions": int(len(top1)), "top1": float(top1.mean()), "top10": float(top10.mean()),
            "p_true": float(ptrue.mean()),
            "by_tercile": [{"top1": float(top1[terc == k].mean()), "top10": float(top10[terc == k].mean())}
                           for k in range(3)]}


def recover(run, dev, OUT):
    p = OUT / "results/recover.json"
    if done(p, "recover"):
        return
    P = G["recover"]
    model, enc, args, C, _ = PL.load(run, dev=dev)
    assert Path(args.corpus).name == Path(G["corpus"]).name, f"model corpus {args.corpus} != {G['corpus']}"
    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    va, n_lt2, n_nosp = usable(enc, np.where(ok & (split == "val"))[0])     # 要有一个可见、一个被遮
    tgt = targets(enc, C)
    taxa = np.where(C.is_taxon)[0]
    col = -np.ones(C.V, np.int64); col[taxa] = np.arange(len(taxa))
    tr = np.where(ok & (split == "train"))[0]
    tr = np.random.default_rng(P["seed"]).choice(tr, min(P["prior_runs"], len(tr)), replace=False)
    prior = rank_prior(C, enc, tr, args.max_len, P["prior_alpha"])
    # 按位置 kNN：和 b 格共用同一套表（knn_tables / knn_pos_probs），参数也取自 b 格，保证两格 kNN 是同一件事
    Ptr, Ptr_n, Trank = knn_tables(enc, C, tr, taxa, col)
    Q = G["recover_bc"]; K, mix = Q["knn"], Q["knn_pos_mix"]
    tmask = np.isin(taxa, tgt)                          # 只在这些 taxon 列上归一（只遮种的模型：只有种）

    def restrict_tax(q):
        q = q * tmask
        return q / np.maximum(q.sum(1, keepdims=True), 1e-12)

    views = {h: make_items(enc, va, h, P["seed"]) for h in P["hidden"]}
    out = {"n_val_runs": int(len(va)), "n_dropped_lt2_taxa": n_lt2, "n_dropped_no_species": n_nosp,
           "n_prior_runs": int(len(tr)), "vocab": int(C.V), "n_targets": int(len(tgt)),
           "species_only": bool(getattr(enc, "mask_sp", False)), "random_top10": 10 / len(tgt), "curves": {}}

    def one(tag, model, prior=None):
        out["curves"][tag] = []
        for h in P["hidden"]:
            r = score(model, *views[h], dev, tgt, prior=prior)
            out["curves"][tag].append(dict(r, hidden=h, visible=round(1 - h, 2)))
            print(tag, f"visible {1 - h:.2f} top1 {r['top1']:.4f} top10 {r['top10']:.4f}", flush=True)
    one("rank_prior", None, prior)
    one("selected", model)
    del model
    one("untrained", PL.load(run, C=C, trained=False, seed=G["untrained"]["seed"], dev=dev)[0])
    # kNN 对照：逐位置分布（taxon 列空间）只在种上归一后直接打分，和上面三个同样的 top-10 / 三档口径
    out["curves"]["knn_pos"] = []
    for h in P["hidden"]:
        items, meta = views[h]
        kp = [restrict_tax(q) for q in knn_pos_probs(items, meta, col, Ptr, Ptr_n, Trank, K, mix)]
        r = score_probs(kp, meta, col)
        out["curves"]["knn_pos"].append(dict(r, hidden=h, visible=round(1 - h, 2)))
        print("knn_pos", f"visible {1 - h:.2f} top1 {r['top1']:.4f} top10 {r['top10']:.4f}", flush=True)
    dump(out, p)


# ---------------------------------------------------------------- b 被遮部分的组成（Bray-Curtis）
def run_counts(C, enc, r):
    """token -> 读数，合并方式和 encode 在评测时一样。"""
    tok, cnt = C.run_tokens(r)
    tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
    if enc.region_filter:
        m = C.resolvable.get(enc.regions[r])
        if m is not None:
            tok = np.where(C.is_species[tok] & ~m[tok], C.to_genus[tok], tok)
    u, inv = np.unique(tok, return_inverse=True)
    return dict(zip(u.tolist(), np.bincount(inv, weights=cnt).tolist()))


@torch.no_grad()
def position_probs(model, items, meta, dev, taxa, batch=128):
    """每个被遮位置一个分布，只在 taxon token 上重新归一。"""
    out = []
    for s in range(0, len(items), batch):
        b = {k: v.to(dev) for k, v in collate(items[s:s + batch]).items()}
        lg = model.tok_head(model(b)).float()
        for j, m in enumerate(meta[s:s + batch]):
            out.append(lg[j, torch.as_tensor(m["sel"], device=dev)][:, taxa].softmax(-1).cpu().numpy())
    return out


def knn_tables(enc, C, tr, taxa, col):
    """按位置 kNN 用的训练样本：0/1 出现矩阵（找近邻）和按名次排的菌（看近邻同一名次是什么）。
    b 格和 c 格共用同一套，保证两格的 kNN 对照是同一件事。"""
    Ptr = np.zeros((len(tr), len(taxa)), np.float32)
    seqs = []
    for i, r in enumerate(tr):
        x = enc.encode(int(r))
        c = col[x["id"][x["is_tax"]]]
        Ptr[i, c] = 1
        seqs.append(c)
    Trank = -np.ones((len(tr), max(map(len, seqs))), np.int64)
    for i, c in enumerate(seqs):
        Trank[i, :len(c)] = c
    Ptr_n = Ptr / np.maximum(np.linalg.norm(Ptr, axis=1, keepdims=True), 1e-12)
    return Ptr, Ptr_n, Trank


def knn_pos_probs(items, meta, col, Ptr, Ptr_n, Trank, K, mix):
    """每个被遮位置一个 kNN 分布：50 个近邻在"同一名次"上是哪些菌，按相似度加权，
    再混入 mix 份"近邻里含这个菌的比例"（近邻在该名次没有菌时也有分）。"""
    Vis = np.zeros((len(items), Ptr.shape[1]), np.float32)
    for i, (x, m) in enumerate(zip(items, meta)):
        Vis[i, col[x["id"][np.setdiff1d(np.where(x["is_tax"])[0], m["sel"])]]] = 1
    S_ = (Vis / np.maximum(np.linalg.norm(Vis, axis=1, keepdims=True), 1e-12)) @ Ptr_n.T
    nb = np.argpartition(-S_, K, axis=1)[:, :K]
    w = np.take_along_axis(S_, nb, 1)
    pres = (w[:, :, None] * Ptr[nb]).sum(1)
    out = []
    for i, m in enumerate(meta):
        ids = Trank[nb[i]][:, np.minimum(m["tpos"], Trank.shape[1] - 1)]     # [近邻, 被遮位置]
        q = np.zeros((len(m["tpos"]), Ptr.shape[1]))
        jj, kk = np.nonzero(ids >= 0)
        np.add.at(q, (kk, ids[jj, kk]), w[i, jj])
        q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
        q = (1 - mix) * q + mix * pres[i] / max(pres[i].sum(), 1e-12)        # 近邻在这个名次上没有菌时也有分
        out.append(q / q.sum(1, keepdims=True))
    return out


def score_probs(probs, meta, col):
    """和 score() 一样的 top-1/top-10，但输入是已经归一好的逐位置分布列表（用于 kNN 对照）。"""
    top1, top10, rank = [], [], []
    for q, m in zip(probs, meta):
        true = col[m["true"]]
        pt = q[np.arange(len(true)), true]
        top1.append(q.argmax(1) == true)
        top10.append((q > pt[:, None]).sum(1) < 10)
        rank.append(m["rank"])
    top1, top10, rank = (np.concatenate(v) for v in (top1, top10, rank))
    terc = np.minimum((rank * 3).astype(int), 2)        # 0 = 样本里最多的三分之一
    return {"n_positions": int(len(top1)), "top1": float(top1.mean()), "top10": float(top10.mean()),
            "by_tercile": [{"top1": float(top1[terc == k].mean()), "top10": float(top10[terc == k].mean())}
                           for k in range(3)]}


def recover_bc(run, dev, OUT):
    """和 b 原来一样的遮盖（make_items，同一套随机数）。每个被遮位置的预测分布乘这个位置的真实读数，
    加起来就是预测的被遮部分组成；和真实的被遮部分比 Bray-Curtis 相似度（1 = 完全一样）。每个样本一个数。"""
    p = OUT / "results/recover_bc.json"
    if done(p, "recover_bc"):
        return
    P, Q = G["recover"], G["recover_bc"]
    model, enc, args, C, _ = PL.load(run, dev=dev)
    un = PL.load(run, C=C, trained=False, seed=G["untrained"]["seed"], dev=dev)[0]
    taxa = np.where(C.is_taxon)[0]
    col = -np.ones(C.V, np.int64); col[taxa] = np.arange(len(taxa))
    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    va = usable(enc, np.where(ok & (split == "val"))[0])[0]
    tmask = np.isin(taxa, targets(enc, C))              # 要猜的 token（只遮种的模型：只有种），所有方法都只在这些上归一

    def restrict(q):
        q = q * tmask
        return q / np.maximum(q.sum(1, keepdims=True), 1e-12)
    tr = np.where(ok & (split == "train"))[0]
    tr = np.random.default_rng(P["seed"]).choice(tr, min(P["prior_runs"], len(tr)), replace=False)
    prior = rank_prior(C, enc, tr, args.max_len, P["prior_alpha"])[:, taxa]
    prior = prior / prior.sum(1, keepdims=True)
    # 按位置 kNN 用的训练样本：和 c 格共用同一套表（knn_tables）
    Ptr, Ptr_n, Trank = knn_tables(enc, C, tr, taxa, col)
    cnts = [run_counts(C, enc, int(r)) for r in va]
    K, mix = Q["knn"], Q["knn_pos_mix"]
    out = {"n_val_runs": int(len(va)), "n_prior_runs": int(len(tr)), "n_taxa": int(len(taxa)),
           "n_targets": int(tmask.sum()), "species_only": bool(getattr(enc, "mask_sp", False)), "curves": {}}
    for h in P["hidden"]:
        items, meta = make_items(enc, va, h, P["seed"])
        probs = {"selected": position_probs(model, items, meta, dev, taxa),
                 "untrained": position_probs(un, items, meta, dev, taxa),
                 "rank_prior": [prior[np.minimum(m["tpos"], len(prior) - 1)] for m in meta],
                 "knn_pos": knn_pos_probs(items, meta, col, Ptr, Ptr_n, Trank, K, mix)}
        probs = {k: [restrict(q) for q in v] for k, v in probs.items()}
        bc = {k: [] for k in probs}
        for i, m in enumerate(meta):
            hcnt = np.array([cnts[i][int(t)] for t in m["true"]])
            truth = np.zeros(len(taxa)); np.add.at(truth, col[m["true"]], hcnt)
            for k in probs:
                pred = (hcnt[:, None] * probs[k][i]).sum(0)
                bc[k].append(np.minimum(pred, truth).sum() / hcnt.sum())
        for k, v in bc.items():
            v = np.asarray(v)
            out["curves"].setdefault(k, []).append(dict(hidden=h, visible=round(1 - h, 2), n=int(len(v)),
                                                        mean=float(v.mean()), median=float(np.median(v)),
                                                        q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75))))
        print(f"recover_bc visible {1 - h:.2f} " + " ".join(f"{k} {np.mean(v):.3f}" for k, v in bc.items()), flush=True)
    dump(out, p)


# ---------------------------------------------------------------- b 恢复组成的嵌入余弦（模仿 MGM 图 2b）
def embed_cos(run, dev, OUT):
    """仿 MGM 图 2b：给模型一部分菌做提示，补全后取"重建组成的均值池化嵌入"，和"原始组成的嵌入"算余弦。
    模型看得到的名次位置保留、看不到的变 [MASK]；模型在每个被遮位置输出一个种，替换回后算嵌入。
    12-05 负责人改为箱线图、只画 OralMicro-FM（放在 b 格），所以只算选定模型这一组；
    保存每个样本的余弦值（values），箱线图直接用。横轴可见比例 10%~100%，步长 10。"""
    p = OUT / "results/embed_cos.json"
    if done(p, "embed_cos"):
        return
    P = G["recover"]
    model, enc, args, C, _ = PL.load(run, dev=dev)
    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    va = np.where(ok & (split == "val"))[0]
    rng0 = np.random.default_rng(P["seed"])
    va = np.sort(rng0.choice(va, min(G["embed_cos"]["n_runs"], len(va)), replace=False))
    sp_ids = np.where(C.is_species)[0]

    def raw(x):
        """原样（不动任何 token）的编码；和评测时一样只取前 max_len 个菌。"""
        return enc.encode(int(x))

    @torch.no_grad()
    def embed(model, seqs, batch=128):
        out = []
        for s in range(0, len(seqs), batch):
            b = {k: v.to(dev) for k, v in collate(seqs[s:s + batch]).items()}
            h = model(b)
            out.append(model.pool(h, b)["mean"].float().cpu().numpy())
        return np.concatenate(out, 0)

    def cos(a, b):
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        return (a * b).sum(1)

    @torch.no_grad()
    def pred_batch(model, items, sels, batch=256):
        """批量前向一次，返回每个样本在其被遮位置上的 argmax 种 id（只在种 token 里挑）。"""
        out = []
        si = torch.as_tensor(sp_ids, device=dev)
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            b = {k: v.to(dev) for k, v in collate(chunk).items()}
            lg = model.tok_head(model(b)).float()
            for j, sel in enumerate(sels[s:s + batch]):
                sub = lg[j, torch.as_tensor(sel, device=dev)][:, si]
                out.append(sp_ids[sub.argmax(-1).cpu().numpy()])
        return out

    x0s = [raw(r) for r in va]
    z_orig = embed(model, x0s)
    ebc = G["embed_cos"]; res = []
    for vis in ebc["visible"]:
        v = vis / 100.0
        masks, sels, idxs = [], [], []                    # 只放真的有 >=2 个可遮位置的样本
        for i, x0 in enumerate(x0s):
            cand = cand_pos(enc, x0)
            if len(cand) < 2:
                continue
            n_keep = min(len(cand) - 1, max(1, int(round(v * len(cand)))))     # 至少遮一个
            rng = np.random.default_rng(ebc["seed"] * 1_000_003 + int(va[i]) + int(vis))
            keep = np.sort(rng.choice(cand, n_keep, replace=False))
            sel = np.setdiff1d(cand, keep)
            xm = {k: (vv.copy() if isinstance(vv, np.ndarray) else vv) for k, vv in x0.items()}
            xm["id"] = x0["id"].copy(); xm["id"][sel] = enc.mask_id
            masks.append(xm); sels.append(sel); idxs.append(i)
        pm = pred_batch(model, masks, sels)
        rec = []
        for j, (xm, sel) in enumerate(zip(masks, sels)):
            y = {k: (vv.copy() if isinstance(vv, np.ndarray) else vv) for k, vv in xm.items()}
            y["id"] = xm["id"].copy(); y["id"][sel] = pm[j]
            rec.append(y)
        c = cos(z_orig[idxs], embed(model, rec))
        lv = {"visible": vis, "selected": dict(n=int(len(c)), mean=float(c.mean()), median=float(np.median(c)),
                                              std=float(c.std()), q25=float(np.quantile(c, 0.25)),
                                              q75=float(np.quantile(c, 0.75)),
                                              values=[round(float(x), 4) for x in c])}   # 每个样本一个点，箱线图用
        res.append(lv)
        print("embed_cos visible %d selected %.3f" % (vis, c.mean()), flush=True)
    dump({"n_runs": int(len(va)), "levels": res}, p)


# ---------------------------------------------------------------- 嵌入（d、e 两格要用）
def embed(run, dev, OUT, threads):
    """选定模型和未训练对照各写一份 benchmark 样本的嵌入，用 core/c03_embed.py，放在 OUT/emb/ 下。"""
    emb = OUT / "emb"
    un = OUT / "untrained"
    if not (un / "last.pt").exists():                   # 未训练对照：同结构、同编码，权重随机初始化
        model, _, _, _, ck = PL.load(run, trained=False, seed=G["untrained"]["seed"])
        un.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "args": ck["args"], "step": 0, "n_study": ck.get("n_study", 0),
                    "untrained_copy_of": str(run)}, un / "last.pt")
    env = dict(os.environ, BENCH_EMB=str(emb))
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    for tag, r in (("f03_selected", run), ("f03_untrained", un)):
        if not done(emb / f"{tag}_mean.npy", f"embed {tag}"):
            cmd = [PY, CORE / "c03_embed.py", "--name", r.name, "--out", r.parent, "--ckpt", "last",
                   "--tag", tag, "--device", dev]
            print("+", " ".join(map(str, cmd)), flush=True)
            subprocess.run(list(map(str, cmd)), check=True, cwd=CORE, env=env)


# ---------------------------------------------------------------- d 口腔部位聚类
def site(OUT):
    p = OUT / "results/site.json"
    if done(p, "site"):
        return
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.neighbors import NearestNeighbors
    import benchlib as BL
    P = G["site"]
    bi = {r: i for i, r in enumerate(BL.load_runs())}
    d = pd.read_csv(f"{BL.TASKS_DIR}/site.tsv", sep="\t", keep_default_na=False)
    d = d[d.run.isin(bi)]
    if len(d) > P["runs"]:
        d = d.sample(P["runs"], random_state=P["seed"])
    rows = d.run.map(bi).to_numpy()
    y = d.y.to_numpy().astype(str)
    L = np.log(BL.load_counts("species")[rows] + 0.5)   # 种级 CLR：不用模型的对照
    feats = {"fm": np.load(OUT / "emb/f03_selected_mean.npy")[rows], "clr": L - L.mean(1, keepdims=True)}
    out = {"n_runs": int(len(y)), "n_sites": int(len(set(y))),
           "purity_chance": float((pd.Series(y).value_counts(normalize=True) ** 2).sum())}
    xy = {}
    for k, X in feats.items():
        Z = PCA(P["pca"], random_state=P["seed"]).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-8))
        nn = NearestNeighbors(n_neighbors=P["knn"] + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
        lab = KMeans(len(set(y)), n_init=P["kmeans_n_init"], random_state=P["seed"]).fit_predict(Z)
        out[k] = {"purity": float((y[nn] == y[:, None]).mean()), "ari": float(adjusted_rand_score(y, lab)),
                  "nmi": float(normalized_mutual_info_score(y, lab))}
        xy[k] = TSNE(2, init="pca", random_state=P["seed"], perplexity=P["tsne_perplexity"]).fit_transform(Z)
        print("site", k, out[k], flush=True)
    np.savez_compressed(OUT / "f03_pretrain_tsne.npz", site=y, fm=xy["fm"].astype(np.float32),
                        clr=xy["clr"].astype(np.float32))
    dump(out, p)


# ---------------------------------------------------------------- e 丰度读出
def abund(OUT):
    p = OUT / "results/abund.json"
    if done(p, "abund"):
        return
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    import benchlib as BL
    P = G["abund"]
    r2i = {r: i for i, r in enumerate(BL.load_runs())}
    Gc, gn = BL.load_counts("genus"), BL.load_names("genus")
    RA = Gc / np.maximum(Gc.sum(1, keepdims=True), 1)
    top = np.argsort(-RA.mean(0))[:P["genera"]]         # 平均丰度最高的若干个属
    d = pd.concat([pd.read_csv(f"{BL.TASKS_DIR}/{t}.tsv", sep="\t", usecols=["run", "study"]) for t in P["tasks"]])
    d = d[d.run.isin(r2i)].drop_duplicates("run")
    if len(d) > P["runs"]:
        d = d.sample(P["runs"], random_state=P["seed"])
    rows = d.run.map(r2i).to_numpy()
    rng = np.random.default_rng(P["seed"])              # 按研究分折：同一个研究的样本只在同一折
    ust = np.unique(d.study.values)
    folds = d.study.map(dict(zip(ust, rng.integers(0, P["folds"], len(ust))))).to_numpy()
    Y = np.log10(RA[rows][:, top] + P["pseudo"])
    feats = {"presence": (Gc[rows] > 0).astype(np.float64),     # 只知道每个属有没有：不含任何丰度信息的下限
             "selected": np.load(OUT / "emb/f03_selected_mean.npy").astype(np.float64)[rows],
             "untrained": np.load(OUT / "emb/f03_untrained_mean.npy").astype(np.float64)[rows]}
    for k, f in P["reference_embeddings"].items():      # 其他模型的现成嵌入，只作参考
        feats[k] = np.load(f"{BL.EMB}/{f}.npy").astype(np.float64)[rows]
    lo, hi, n = P["ridge_alphas_logspace"]
    out = {"genera": [str(gn[t]) for t in top], "n_runs": int(len(rows)), "features": {}}
    for k, X in feats.items():
        Pm = np.zeros_like(Y)
        for f in range(P["folds"]):
            tr, te = folds != f, folds == f
            sc = StandardScaler().fit(X[tr])
            Pm[te] = RidgeCV(alphas=np.logspace(lo, hi, n)).fit(sc.transform(X[tr]), Y[tr]).predict(sc.transform(X[te]))
        r2 = 1 - ((Y - Pm) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        out["features"][k] = {"median": float(np.median(r2)), "per_genus": [float(v) for v in r2]}
        print(f"abund {k:12s} median R2 {np.median(r2):.3f}", flush=True)
    dump(out, p)


# ---------------------------------------------------------------- f 种级读出
def species(OUT):
    """和 e 同一批样本、同一种分折和岭回归；目标换成种：
    最常见 30 个可分辨种的丰度，以及同属两种的 log 读数比值（属级特征原则上读不出这个比值）。"""
    p = OUT / "results/species.json"
    if done(p, "species"):
        return
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    import benchlib as BL
    P, Q = G["abund"], G["species"]
    r2i = {r: i for i, r in enumerate(BL.load_runs())}
    Xs, sp = BL.load_counts("species"), np.asarray(BL.load_names("species"))
    lin = pd.read_csv(f"{BL.FEAT}/species_lineage.tsv", sep="\t", keep_default_na=False).set_index("species").loc[sp]
    res = lin.resolved.astype(str).eq("True").to_numpy()
    d = pd.concat([pd.read_csv(f"{BL.TASKS_DIR}/{t}.tsv", sep="\t", usecols=["run", "study"]) for t in P["tasks"]])
    d = d[d.run.isin(r2i)].drop_duplicates("run")
    if len(d) > P["runs"]:
        d = d.sample(P["runs"], random_state=P["seed"])
    rows = d.run.map(r2i).to_numpy()
    rng = np.random.default_rng(P["seed"])              # 和 e 完全一样的分折
    ust = np.unique(d.study.values)
    folds = d.study.map(dict(zip(ust, rng.integers(0, P["folds"], len(ust))))).to_numpy()
    X = Xs[rows]
    RA = X / np.maximum(X.sum(1, keepdims=True), 1)
    top = np.where(res)[0][np.argsort(-RA[:, res].mean(0))[:Q["species"]]]
    Y = np.log10(RA[:, top] + P["pseudo"])
    # 同属两种：每个属取平均丰度最高、出现率都 >= min_prevalence 的两个可分辨种
    prev, mra = (X > 0).mean(0), RA.mean(0)
    pairs = []
    for g, idx in lin.reset_index().loc[res].groupby("genus").groups.items():
        idx = [i for i in sorted(idx, key=lambda i: -mra[i]) if prev[i] >= Q["min_prevalence"]][:2]
        if len(idx) == 2:
            pairs.append(idx)
    feats = {"presence": (X > 0).astype(np.float64),     # 只知道每个种有没有
             "selected": np.load(OUT / "emb/f03_selected_mean.npy").astype(np.float64)[rows],
             "untrained": np.load(OUT / "emb/f03_untrained_mean.npy").astype(np.float64)[rows]}
    for k, f in P["reference_embeddings"].items():
        feats[k] = np.load(f"{BL.EMB}/{f}.npy").astype(np.float64)[rows]
    alphas = np.logspace(*P["ridge_alphas_logspace"][:2], P["ridge_alphas_logspace"][2])

    def cv_r2(F, Y, m):
        Pm = np.zeros_like(Y)
        for f in range(P["folds"]):
            tr, te = m & (folds != f), m & (folds == f)
            if not te.any():
                continue
            sc = StandardScaler().fit(F[tr])
            Pm[te] = RidgeCV(alphas=alphas).fit(sc.transform(F[tr]), Y[tr]).predict(sc.transform(F[te])).reshape(te.sum(), -1)
        Yt, Pt = Y[m], Pm[m]
        return 1 - ((Yt - Pt) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)
    out = {"species": [str(sp[t]) for t in top], "pairs": [[str(sp[i]), str(sp[j])] for i, j in pairs],
           "n_runs": int(len(rows)), "min_pair_reads": Q["min_pair_reads"], "features": {}}
    allm = np.ones(len(rows), bool)
    for k, F in feats.items():
        r_s = cv_r2(F, Y, allm)
        r_p, n_p = [], []
        for i, j in pairs:
            m = (X[:, i] + X[:, j]) >= Q["min_pair_reads"]
            y = np.log((X[:, i] + 0.5) / (X[:, j] + 0.5))[:, None]
            r_p.append(float(cv_r2(F, y, m)[0])); n_p.append(int(m.sum()))
        out["features"][k] = {"species_median": float(np.median(r_s)), "species_per": [float(v) for v in r_s],
                              "pair_median": float(np.median(r_p)), "pair_per": r_p, "pair_n": n_p}
        print(f"species {k:14s} top-{len(top)} species R2 {np.median(r_s):.3f}  "
              f"within-genus ratio R2 {np.median(r_p):.3f} ({len(pairs)} pairs)", flush=True)
    dump(out, p)


STEPS = ["curves", "recover", "recover_bc", "embed_cos", "site", "abund", "species"]


def collect(run, standin, OUT):
    miss = [s for s in STEPS if not (OUT / f"results/{s}.json").exists()]
    if miss:
        sys.exit(f"missing results: {miss}")
    a = json.load(open(run / "args.json"))
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    out = {"figure": G["figure"], "stand_in": standin,
           "model": {"run": str(run), "name": run.name, "step": int(ck.get("step", -1)),
                     **{k: a[k] for k in ("d", "layers", "heads", "lr", "mask_p")}},
           "grid": G, **{s: json.load(open(OUT / f"results/{s}.json")) for s in STEPS}}
    dump(out, OUT / "f03_pretrain_results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "collect"])
    ap.add_argument("--standin", default="", help="试跑用的模型目录；结果写到 <out>_standin，不是正式结果")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0, help="用 CPU 时的线程数（0 = 不限制）")
    a = ap.parse_args()
    PL.check_md5(G)
    run, standin = PL.model_run(G, a.standin)
    OUT = ROOT / (G["out"] + ("_standin" if standin else ""))
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu"
    print(f"model {run}  stand-in {standin}  out {OUT}  device {dev}", flush=True)
    if a.cmd == "list":
        for s in STEPS:
            print(f"{'done' if (OUT / f'results/{s}.json').exists() else 'pending':8s} {s}")
    elif a.cmd == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        curves(run, standin, OUT)
        recover(run, dev, OUT)
        recover_bc(run, dev, OUT)
        embed_cos(run, dev, OUT)
        embed(run, dev, OUT, a.threads)
        site(OUT)
        abund(OUT)
        species(OUT)
    else:
        collect(run, standin, OUT)


if __name__ == "__main__":
    main()

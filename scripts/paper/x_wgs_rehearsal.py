"""图 5（16S -> 宏基因组）的试跑：不是正式结果，只用来决定图 5 怎么做。不训练任何模型。

只算 OralMicro-FM（网格搜索选定的那一格）、同结构未训练网络、种级 CLR、属级 CLR 四种特征：
  b 配对检索：同一份样本的宏基因组 run 和 16S run，用宏基因组那一份去 16S 候选里找它的搭档
  d 标注迁移：线性探针在 16S 任务上训练，在宏基因组任务上测试（规则在看到结果之前定下，不再改）
  e 遮盖恢复：和图 3 b 同一套算法，样本换成宏基因组语料的样本；对照的先验和近邻仍来自 16S 训练样本

usage (LAN, env fm-bench):
  python scripts/paper/x_wgs_rehearsal.py [--device cuda] [--only b,d,e]
写 runs_paper/x_wgs_rehearsal/{b,d,e}.json 和中间的嵌入。
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate, Corpus  # noqa: E402
import f03_pretrain_run as F  # noqa: E402  （只借用遮盖恢复的函数和它的 grid）

import probe  # noqa: E402  （16S benchmark 的探针：fit_predict 原样复用）
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, mean_absolute_error, r2_score  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

SEL = ROOT / "runs_paper/gs_hybrid/s2/d512_l8_h8_lr0.0005_m0.3"
UNT = ROOT / "runs_paper/f03/untrained"
WGS = ROOT / "data/preprocess/corpus/WGS_985_test"
B16, BW = ROOT / "bench", ROOT / "bench/wgs"
BD16, BWD = bench_data(B16), bench_data(BW)
OUT = ROOT / "runs_paper/x_wgs_rehearsal"
FEATS = ["oralfm", "untrained", "clr_species", "clr_genus"]


def dump(obj, name):
    json.dump(obj, open(OUT / name, "w"), indent=1)
    print("wrote", OUT / name, flush=True)


@torch.no_grad()
def embed(model, enc, rows, dev, batch=128):
    """和 c03_embed.py 一样：菌位置的平均池化。"""
    out = []
    for s in range(0, len(rows), batch):
        b = {k: v.to(dev) for k, v in collate([enc.encode(int(r)) for r in rows[s:s + batch]]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = model.pool(model(b), b)["mean"]
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def models(dev):
    """选定模型（best，和 benchmark 的嵌入一致）和未训练对照；各配 16S 语料和宏基因组语料两个编码器。"""
    m, enc16, args, C16, _ = PL.load(SEL, ckpt="best", dev=dev)
    u = PL.load(UNT, C=C16, ckpt="last", dev=dev)[0]
    Cw = Corpus(str(WGS))
    assert Cw.vocab.token.tolist() == C16.vocab.token.tolist()
    encw = PL.make_encoder(Cw, args, train=False)
    return {"oralfm": m, "untrained": u}, enc16, encw, C16, Cw, args


def clr(X, keep=None):
    L = np.log(X + 0.5)
    L = L - L.mean(1, keepdims=True)
    return L if keep is None else L[:, keep]


def token_counts(C, rows, genus):
    """语料里的 token 读数（不做扩增区折叠）；genus=True 时把种折到属。"""
    taxa = np.where(C.is_taxon)[0]
    col = -np.ones(C.V, np.int64); col[taxa] = np.arange(len(taxa))
    X = np.zeros((len(rows), len(taxa)))
    for i, r in enumerate(rows):
        tok, cnt = C.run_tokens(int(r))
        tok = tok.astype(np.int64)
        m = C.is_taxon[tok]
        tok, cnt = tok[m], cnt[m]
        if genus:
            tok = C.to_genus[tok]
        np.add.at(X[i], col[tok], cnt)
    return X


# ---------------------------------------------------------------- b 配对检索
def retrieval(Q, Cd, true, q_study, c_study, zscore):
    if zscore:                                          # 两种测序各自标准化，去掉平台的整体偏移
        Q = (Q - Q.mean(0)) / (Q.std(0) + 1e-8); Cd = (Cd - Cd.mean(0)) / (Cd.std(0) + 1e-8)
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Cn = Cd / np.maximum(np.linalg.norm(Cd, axis=1, keepdims=True), 1e-12)
    S_ = Qn @ Cn.T
    st = S_[np.arange(len(Q)), true]
    res = {}
    for pool in ("all", "same_study"):
        ok = np.ones_like(S_, bool) if pool == "all" else (q_study[:, None] == c_study[None, :])
        rank = 1 + ((S_ > st[:, None]) & ok).sum(1)
        res[pool] = dict(rank=rank, n=ok.sum(1))
    return res


def summ(rank, n):
    return dict(n=int(len(rank)), top1=float((rank == 1).mean()), top10=float((rank <= 10).mean()),
                mrr=float((1 / rank).mean()), median_rank=float(np.median(rank)),
                chance_top1=float((1 / n).mean()), chance_top10=float(np.minimum(10 / n, 1).mean()),
                mean_pool=float(n.mean()))


def panel_b(dev):
    M, enc16, encw, C16, Cw, _ = models(dev)
    P = pd.read_csv(BWD / "pairs_16s.tsv", sep="\t")
    P["rw"] = P.run_wgs.map(Cw.row_of); P["rs"] = P.run_16s.map(C16.row_of)
    n0 = len(P)
    P = P[P.rw.notna() & P.rs.notna()].reset_index(drop=True)
    P["rw"] = P.rw.astype(int); P["rs"] = P.rs.astype(int)
    qc_w = Cw.runs.qc.to_numpy()[P.rw] == 1; qc_s = C16.runs.qc.to_numpy()[P.rs] == 1
    print(f"b: {n0} pair rows, {len(P)} in both corpora, QC wgs {qc_w.sum()} 16S {qc_s.sum()}", flush=True)
    P = P[qc_w & qc_s].reset_index(drop=True)
    cand = np.unique(P.rs)                              # 候选 = 所有搭档 16S run（去重）
    true = np.searchsorted(cand, P.rs)
    c_study = P.groupby("rs").study.first().reindex(cand).to_numpy()
    q_study = P.study.to_numpy()
    X = {}
    for k, m in M.items():
        X[k] = (embed(m, encw, P.rw.to_numpy(), dev), embed(m, enc16, cand, dev))
    for k, g in (("clr_species", False), ("clr_genus", True)):
        A, B_ = token_counts(Cw, P.rw.to_numpy(), g), token_counts(C16, cand, g)
        keep = (np.vstack([A, B_]) > 0).mean(0) >= 0.001
        X[k] = (clr(A, keep), clr(B_, keep))
    out = dict(n_pair_rows=int(len(P)), n_candidates=int(len(cand)), n_samples=int(P["sample"].nunique()),
               studies=P.study.value_counts().to_dict(), split_16s=P.split_16s.value_counts().to_dict(),
               note="split_16s = where the 16S partner run sits in the pretraining split; heldout = never seen",
               res={})
    for k in FEATS:
        out["res"][k] = {}
        for z in (True, False):
            R = retrieval(X[k][0].astype(np.float64), X[k][1].astype(np.float64), true, q_study, c_study, z)
            for pool, v in R.items():
                d = {"all": summ(v["rank"], v["n"])}
                for s in ("heldout", "val", "train"):
                    m = (P.split_16s == s).to_numpy()
                    d[s] = summ(v["rank"][m], v["n"][m])
                d["by_study_heldout"] = {st: summ(v["rank"][mm], v["n"][mm]) for st in np.unique(q_study)
                                         if (mm := (q_study == st) & (P.split_16s == "heldout").to_numpy()).sum() >= 5}
                out["res"][k][f"{'z' if z else 'raw'}__{pool}"] = d
    dump(out, "b.json")
    for key in ("z__all", "z__same_study", "raw__all", "raw__same_study"):
        for s in ("heldout", "all"):
            print(f"b {key:16s} {s:8s} " + "  ".join(
                f"{k} top1 {out['res'][k][key][s]['top1']:.3f} top10 {out['res'][k][key][s]['top10']:.3f} "
                f"mrr {out['res'][k][key][s]['mrr']:.3f}" for k in FEATS) +
                f"  chance top1 {out['res']['oralfm'][key][s]['chance_top1']:.3f} n {out['res']['oralfm'][key][s]['n']}",
                flush=True)


# ---------------------------------------------------------------- d 标注迁移（16S 训练 -> 宏基因组测试）
def load_feat(B, kind):
    z = np.load(bench_data(B) / f"feat/{kind}_counts.npz")
    shape = tuple(z["shape"])
    X = np.zeros(shape)
    X[np.repeat(np.arange(shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
    names = [l.rstrip("\n") for l in open(bench_data(B) / f"feat/{kind}_names.txt") if l.strip()]
    assert len(names) == shape[1]
    return X, names


def runs_of(B):
    return [l.strip() for l in open(bench_data(B) / "feat/runs.txt") if l.strip()]


def score(kind, y, p):
    if kind == "reg":
        return dict(spearman=float(spearmanr(y, p)[0]), mae=float(mean_absolute_error(y, p)), r2=float(r2_score(y, p)),
                    bias=float(np.mean(p - y)))
    return dict(auroc=float(roc_auc_score(y, p[:, 1])), bal_acc=float(balanced_accuracy_score(y, p.argmax(1))),
                pred_pos=float((p.argmax(1) == 1).mean()), true_pos=float(np.mean(y)))


def panel_d(dev):
    M, enc16, encw, C16, Cw, _ = models(dev)
    r16, rw = runs_of(B16), runs_of(BW)
    i16, iw = {r: i for i, r in enumerate(r16)}, {r: i for i, r in enumerate(rw)}
    X16, Xw = {}, {}
    X16["oralfm"] = np.load(B16 / "emb/fm_hyb_sel_mean.npy").astype(np.float64)
    X16["untrained"] = np.load(B16 / "emb/fm_hyb_untrained_mean.npy").astype(np.float64)
    rows = np.array([Cw.row_of[r] for r in rw])
    for k, m in M.items():
        Xw[k] = embed(m, encw, rows, dev).astype(np.float64)
    old = np.load(BW / "emb/fm_hyb_sel_mean.npy")
    print(f"d: wgs embedding vs existing bench/wgs/emb/fm_hyb_sel_mean.npy: max abs diff {np.abs(old - Xw['oralfm']).max():.4f}",
          flush=True)
    for kind in ("species", "genus"):                   # 两边的表按名字对齐到并集；过滤只看 16S 一侧（训练侧）
        A, na = load_feat(B16, kind); Bm, nb = load_feat(BW, kind)
        names = sorted(set(na) | set(nb)); ix = {n: i for i, n in enumerate(names)}
        UA = np.zeros((len(A), len(names))); UA[:, [ix[n] for n in na]] = A
        UB = np.zeros((len(Bm), len(names))); UB[:, [ix[n] for n in nb]] = Bm
        keep = (UA > 0).mean(0) >= 0.001
        X16[f"clr_{kind}"], Xw[f"clr_{kind}"] = clr(UA, keep), clr(UB, keep)
        print(f"d: {kind} names 16S {len(na)} wgs {len(nb)} union {len(names)} kept {int(keep.sum())}", flush=True)
    out = {"rule": "probe trained on the 16S task (studies that also appear in the WGS task removed), tested on all "
                   "WGS task runs; same probe as the benchmark (scripts/paper/bench/probe.py fit_predict, lr). "
                   "within_wgs = 5-fold study-grouped CV inside the WGS task (fold_grp), reference only.",
           "tasks": {}}
    for t in ("site", "sex", "age"):
        a = pd.read_csv(BD16 / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
        w = pd.read_csv(BWD / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
        if t == "site":
            a = a[a.y.isin(["saliva", "subgingival_plaque"])]
        n_before = len(a)
        a = a[~a.study.isin(set(w.study))].reset_index(drop=True)
        shared = len(set(a["sample"]) & set(w["sample"]))
        kind = "reg" if t == "age" else "bin"
        if kind == "reg":
            ya, yw = a.y.astype(float).to_numpy(), w.y.astype(float).to_numpy()
        else:
            cls = sorted(set(a.y)); assert set(w.y) <= set(cls), (cls, set(w.y))
            ya, yw = a.y.map(cls.index).to_numpy(), w.y.map(cls.index).to_numpy()
        ra, rwi = a.run.map(i16).to_numpy(), w.run.map(iw).to_numpy()
        g = np.concatenate([a.split_group.to_numpy(), w.split_group.to_numpy()])
        tr, te = np.arange(len(a)), len(a) + np.arange(len(w))
        y = np.concatenate([ya, yw])
        T = dict(n_train_16s=int(len(a)), n_train_dropped_shared_study=int(n_before - len(a)),
                 train_studies=int(a.study.nunique()), n_test_wgs=int(len(w)), test_studies=int(w.study.nunique()),
                 shared_samples_after_drop=int(shared), res={})
        fold = w.fold_grp.to_numpy()
        for k in FEATS:
            X = np.vstack([X16[k][ra], Xw[k][rwi]])
            p, C_ = probe.fit_predict(X, y, g, tr, te, "lr", kind, 2)
            r = dict(transfer=dict(score(kind, yw, p), C=C_))
            pw = np.zeros(len(w)) if kind == "reg" else np.zeros((len(w), 2))
            Xo, go = Xw[k][rwi], w.split_group.to_numpy()
            for f in np.unique(fold):
                a_, b_ = np.where(fold != f)[0], np.where(fold == f)[0]
                pw[b_] = probe.fit_predict(Xo, yw, go, a_, b_, "lr", kind, 2)[0]
            r["within_wgs"] = score(kind, yw, pw)
            T["res"][k] = r
            key = "spearman" if kind == "reg" else "auroc"
            print(f"d {t:5s} {k:12s} 16S->WGS {key} {r['transfer'][key]:.3f}  within-WGS {r['within_wgs'][key]:.3f}  "
                  + json.dumps({a: round(b, 3) for a, b in r["transfer"].items()}), flush=True)
        out["tasks"][t] = T
    dump(out, "d.json")


# ---------------------------------------------------------------- e 遮盖恢复（样本换成宏基因组）
def panel_e(dev):
    P, Q = F.G["recover"], F.G["recover_bc"]
    model, enc16, args, C16, _ = PL.load(SEL, dev=dev)             # last，和图 3 b 一样
    un = PL.load(SEL, C=C16, trained=False, seed=F.G["untrained"]["seed"], dev=dev)[0]
    Cw = Corpus(str(WGS))
    encw = PL.make_encoder(Cw, args, train=False)
    taxa = np.where(C16.is_taxon)[0]
    col = -np.ones(C16.V, np.int64); col[taxa] = np.arange(len(taxa))
    va = np.where((Cw.runs.qc == 1).to_numpy())[0]
    va = va[np.array([int(encw.encode(int(r))["is_tax"].sum()) for r in va]) >= 2]
    ok, split = (C16.runs.qc == 1).to_numpy(), C16.runs.split.to_numpy()
    tr = np.where(ok & (split == "train"))[0]
    tr = np.random.default_rng(P["seed"]).choice(tr, min(P["prior_runs"], len(tr)), replace=False)
    prior = F.rank_prior(C16, enc16, tr, args.max_len, P["prior_alpha"])[:, taxa]
    prior = prior / prior.sum(1, keepdims=True)
    Ptr = np.zeros((len(tr), len(taxa)), np.float32)
    seqs = []
    for i, r in enumerate(tr):
        x = enc16.encode(int(r))
        c = col[x["id"][x["is_tax"]]]
        Ptr[i, c] = 1
        seqs.append(c)
    Trank = -np.ones((len(tr), max(map(len, seqs))), np.int64)
    for i, c in enumerate(seqs):
        Trank[i, :len(c)] = c
    Ptr_n = Ptr / np.maximum(np.linalg.norm(Ptr, axis=1, keepdims=True), 1e-12)
    cnts = [F.run_counts(Cw, encw, int(r)) for r in va]
    K, mix = Q["knn"], Q["knn_pos_mix"]
    st = Cw.runs.study.to_numpy()[va]
    seen = set(C16.runs.study[np.isin(split, ["train", "val"])])
    new = ~np.isin(st, list(seen))                      # 研究不在 16S 训练 / 验证语料里的宏基因组样本
    ntax = np.array([len(c) for c in cnts])
    out = {"n_wgs_runs": int(len(va)), "n_wgs_runs_study_not_in_16s_pretraining": int(new.sum()),
           "n_studies": int(len(set(st))), "median_taxa_per_run": float(np.median(ntax)),
           "n_prior_runs": int(len(tr)), "n_taxa": int(len(taxa)), "curves": {}, "curves_new_study": {}}
    per = {}
    for h in P["hidden"]:
        items, meta = F.make_items(encw, va, h, P["seed"])
        probs = {"selected": F.position_probs(model, items, meta, dev, taxa),
                 "untrained": F.position_probs(un, items, meta, dev, taxa),
                 "rank_prior": [prior[np.minimum(m["tpos"], len(prior) - 1)] for m in meta]}
        Vis = np.zeros((len(va), len(taxa)), np.float32)
        for i, (x, m) in enumerate(zip(items, meta)):
            Vis[i, col[x["id"][np.setdiff1d(np.where(x["is_tax"])[0], m["sel"])]]] = 1
        S_ = (Vis / np.maximum(np.linalg.norm(Vis, axis=1, keepdims=True), 1e-12)) @ Ptr_n.T
        nb = np.argpartition(-S_, K, axis=1)[:, :K]
        w = np.take_along_axis(S_, nb, 1)
        pres = (w[:, :, None] * Ptr[nb]).sum(1)
        kp = []
        for i, m in enumerate(meta):
            ids = Trank[nb[i]][:, np.minimum(m["tpos"], Trank.shape[1] - 1)]
            q = np.zeros((len(m["tpos"]), len(taxa)))
            jj, kk = np.nonzero(ids >= 0)
            np.add.at(q, (kk, ids[jj, kk]), w[i, jj])
            q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
            q = (1 - mix) * q + mix * pres[i] / max(pres[i].sum(), 1e-12)
            kp.append(q / q.sum(1, keepdims=True))
        probs["knn_pos"] = kp
        bc = {k: [] for k in probs}
        for i, m in enumerate(meta):
            hcnt = np.array([cnts[i][int(t)] for t in m["true"]])
            truth = np.zeros(len(taxa)); np.add.at(truth, col[m["true"]], hcnt)
            for k in probs:
                pred = (hcnt[:, None] * probs[k][i]).sum(0)
                bc[k].append(np.minimum(pred, truth).sum() / hcnt.sum())
        for k, v in bc.items():
            v = np.asarray(v); per[f"{k}__{h}"] = v.astype(np.float32)
            for name, m in (("curves", np.ones(len(v), bool)), ("curves_new_study", new)):
                out[name].setdefault(k, []).append(dict(
                    hidden=h, visible=round(1 - h, 2), n=int(m.sum()), mean=float(v[m].mean()),
                    median=float(np.median(v[m])), q25=float(np.quantile(v[m], 0.25)), q75=float(np.quantile(v[m], 0.75))))
        print(f"e visible {1 - h:.2f} " + " ".join(f"{k} {np.mean(v):.3f}" for k, v in bc.items())
              + " | new studies " + " ".join(f"{k} {np.mean(np.asarray(v)[new]):.3f}" for k, v in bc.items()), flush=True)
    np.savez_compressed(OUT / "e_per_run.npz", run=Cw.runs.run.to_numpy()[va].astype(str), study=st.astype(str),
                        new=new, **per)
    dump(out, "e.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="b,d,e")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    for p in a.only.split(","):
        t = time.time()
        {"b": panel_b, "d": panel_d, "e": panel_e}[p](dev)
        print(f"{p} done in {time.time() - t:.0f}s", flush=True)
    print("DONE_WGS_REHEARSAL", flush=True)


if __name__ == "__main__":
    main()

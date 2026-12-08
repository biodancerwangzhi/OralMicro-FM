"""补充图 S14（菌的 token 嵌入里有没有分类学结构）的运行脚本：按 s14_tokenspace_grid.json 算数字。

做法：取每个种级 token 的输入嵌入，找余弦最近的 10 个 token，数其中有多少和它同门 / 纲 / 目 / 科 / 属。
对照：同结构未训练的模型；随机挑邻居时的期望比例。
这一步（run，a 格）不读任何样本数据，CPU 上几秒钟跑完。

b 格（cooc，11-22 增补）：两个种的向量越像，它们在留出样本里是不是越常一起出现。
  真值：预训练语料留出样本里两个种"有 / 无"的 phi 系数不低于阈值的对算"强共现"；只算留出样本里出现率够高的种。
  打分：种的向量两两的余弦（先减均值）。向量取输出层权重、输入嵌入（和 a 格同一个矩阵）、输入嵌入加属嵌入；未训练的同样算。
  参照：直接用训练样本算的 phi（不经过模型）；"是不是同属"这一个 0/1 指标。
  这一步要读样本数据（留出样本只用来定真值，训练样本只用来算参照），结果另存一个文件，不动 a 格的结果。

在 LAN 上运行（环境 fm-bench）：
  python s14_tokenspace_run.py run [--standin RUN_DIR]    # 写出 OUT/s14_tokenspace_results.json
  python s14_tokenspace_run.py cooc                       # 写出 OUT/s14_cooc_results.json
模型来源和图 3 相同：runs_paper/gs_spf/selected.json；--standin 只用于试跑，结果写到 runs_paper/s14_standin/。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import paperlib as PL  # noqa: E402
from paperlib import ROOT  # noqa: E402

G = json.load(open(HERE / "s14_tokenspace_grid.json"))
COL = {"phylum": 1, "class": 2, "order": 3, "family": 4, "genus": 5}     # HOMD 谱系里各层级在第几列


def cosmat(W):
    W = W - W.mean(0)
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    return W @ W.T


def cooc(run, OUT):
    p = OUT / "s14_cooc_results.json"
    if p.exists():
        sys.exit(f"{p} exists; nothing to do")
    K = G["cooc"]
    model, _, _, C, _ = PL.load(run)
    unt = PL.load(run, C=C, trained=False, seed=G["untrained"]["seed"])[0]
    SP = np.where(C.is_species)[0]
    GEN = C.to_genus[SP]
    R = C.runs

    def phi(split):
        rows = np.where(((R.qc == 1) & (R.split == split)).to_numpy())[0]
        ri = np.concatenate([np.full(C.offsets[r + 1] - C.offsets[r], k) for k, r in enumerate(rows)])
        ci = np.concatenate([C.tok[C.offsets[r]:C.offsets[r + 1]] for r in rows]).astype(np.int64)
        P = (sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(len(rows), C.V))[:, SP] > 0).astype(np.float32)
        n = len(rows)
        co = np.asarray((P.T @ P).todense(), np.float64)
        nj = np.diag(co).copy()
        return (n * co - np.outer(nj, nj)) / np.sqrt(np.maximum(np.outer(nj * (n - nj), nj * (n - nj)), 1e-12)), nj / n, n

    phi_h, prev_h, n_h = phi("heldout")
    phi_t, _, n_t = phi("train")
    keep = np.where(prev_h >= K["min_prev_heldout"])[0]
    iu = np.triu_indices(len(keep), 1)
    tri = lambda M: M[np.ix_(keep, keep)][iu]
    lab = tri(phi_h) >= K["min_phi"]
    dg = tri((GEN[:, None] != GEN[None, :]).astype(float)) > 0
    emb = lambda m: {"output": m.tok_head.weight.detach().numpy()[SP], "input": m.tok.weight.detach().numpy()[SP],
                     "input_plus_genus": m.tok.weight.detach().numpy()[SP] + m.gen.weight.detach().numpy()[GEN]}
    sc = {f"{tag}__{k}": tri(cosmat(W)) for tag, m in (("selected", model), ("untrained", unt)) for k, W in emb(m).items()}
    sc["cooc_train"] = tri(phi_t)
    sc["same_genus"] = (~dg).astype(float)
    out = {"figure": G["figure"], "panel": "b", "model": {"run": str(run), "name": run.name}, "n_species_tokens": int(len(SP)),
           "n_species": int(len(keep)), "n_heldout": int(n_h), "n_train": int(n_t), "min_phi": K["min_phi"],
           "min_prev_heldout": K["min_prev_heldout"], "n_pairs": int(len(lab)), "n_pos": int(lab.sum()),
           "n_pairs_diff_genus": int(dg.sum()), "n_pos_diff_genus": int((lab & dg).sum()), "rows": {}, "roc": {}}
    grid = np.linspace(0, 1, K["roc_points"])
    for k, v in sc.items():
        out["rows"][k] = dict(auroc=float(roc_auc_score(lab, v)), auprc=float(average_precision_score(lab, v)),
                              auroc_diff_genus=float(roc_auc_score(lab[dg], v[dg])), auprc_diff_genus=float(average_precision_score(lab[dg], v[dg])))
        f, t, _ = roc_curve(lab, v)
        out["roc"][k] = [round(float(x), 4) for x in np.interp(grid, f, t)]
        print(f"{k:28s} " + "  ".join(f"{a} {b:.3f}" for a, b in out["rows"][k].items()), flush=True)
    print(f"species {len(keep)}; pairs {len(lab)}, strongly co-occurring {int(lab.sum())} ({lab.mean():.4f})", flush=True)
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "cooc"])
    ap.add_argument("--standin", default="")
    a = ap.parse_args()
    PL.check_md5(G)
    run, standin = PL.model_run(G, a.standin)
    OUT = ROOT / (G["out"] + ("_standin" if standin else ""))
    if a.cmd == "cooc":
        return cooc(run, OUT)
    p = OUT / "s14_tokenspace_results.json"
    if p.exists():
        sys.exit(f"{p} exists; nothing to do")
    K = G["knn"]
    tax = {}                                            # HOMD 编号（如 HMT-096）-> 谱系
    for l in open(ROOT / K["taxonomy"]):
        t, lin = l.rstrip("\n").split("\t")[:2]
        tax.setdefault(t.split("_")[0], [x.split("__")[1] for x in lin.split(";")])
    model, _, _, C, ck = PL.load(run)
    V = C.vocab[C.vocab.kind == "species"]
    keep = [t in tax for t in V.token]
    ids, lin = V.id.to_numpy()[keep], np.array([tax[t] for t in V.token[keep]])
    out = {"figure": G["figure"], "stand_in": standin, "model": {"run": str(run), "name": run.name},
           "n_species_tokens": int(len(ids)), "n_without_lineage": int(len(V) - len(ids)), "k": K["k"],
           "levels": K["levels"], "chance": {}, "n_groups": {}, "selected": {}, "untrained": {}}
    for tag, m in (("selected", model), ("untrained", PL.load(run, C=C, trained=False, seed=G["untrained"]["seed"])[0])):
        W = m.tok.weight.detach().numpy()[ids]
        W = W - W.mean(0)
        W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
        Sm = W @ W.T
        np.fill_diagonal(Sm, -9)                        # 不把自己算作邻居
        nn = np.argsort(-Sm, 1)[:, :K["k"]]
        for lv in K["levels"]:
            y = lin[:, COL[lv]]
            out[tag][lv] = float((y[nn] == y[:, None]).mean())
            cts = pd.Series(y).value_counts()
            out["chance"][lv] = float(((cts[y].to_numpy() - 1) / (len(y) - 1)).mean())
            out["n_groups"][lv] = int(len(cts))
        print(tag, out[tag], flush=True)
    print("chance", out["chance"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()

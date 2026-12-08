"""图 6 d 格（删掉一个共现伙伴，被遮住的菌还猜不猜得出来）的算法函数。由 f06_interp_run.py 调用，不训练任何模型。

做法：遮住样本里的一个种 B，让模型猜它，比较三种输入下 B 的 log 概率（只在种 token 上归一）：
  完整样本；删掉 B 的强共现伙伴 A；删掉对照菌 C。
  A = 样本里和 B 不同属、在预训练语料训练部分里和 B 共现最强（phi 最大，且不低于阈值）的种。
  C = 样本里和 B 不同属、和 B 基本不共现（|phi| 小于阈值）的种里，丰度名次离 A 最近的一个（名次差不超过窗口）。
  下降 = log P(B | 完整) − log P(B | 删掉 X)。
A 和 C 是按共现挑的，所以这一格只回答"模型预测时有没有用到样本里的共现伙伴"，不和共现比高低，也不是因果。
11-22 先用临时脚本 scripts/tmp/tmp_cooc_metrics.py（已归档） 试过（同一做法，随机抽样不同）。
"""
import numpy as np, torch
import scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon
from paperlib import collate


class KO:
    def __init__(self, cx, cfg):
        self.cx, self.cfg, C = cx, cfg, cx.C
        self.SP = np.where(C.is_species)[0]
        self.S = len(self.SP)
        self.col = -np.ones(C.V, np.int64); self.col[self.SP] = np.arange(self.S)
        self.GEN = C.to_genus[self.SP]
        self.SP_t = torch.as_tensor(self.SP, device=cx.dev)
        R = C.runs
        self.held = np.where(((R.qc == 1) & (R.split == "heldout")).to_numpy())[0]
        train = np.where(((R.qc == 1) & (R.split == "train")).to_numpy())[0]
        Pt = self.presence(train)
        n = len(train)
        co = np.asarray((Pt.T @ Pt).todense(), np.float64)
        nj = np.diag(co).copy()
        self.phi = (n * co - np.outer(nj, nj)) / np.sqrt(np.maximum(np.outer(nj * (n - nj), nj * (n - nj)), 1e-12))
        self.prev = nj / n
        self.n_train = n

    def presence(self, rows):
        C = self.cx.C
        ri, ci = [], []
        for k, r in enumerate(rows):
            a, b = C.offsets[r], C.offsets[r + 1]
            ri.append(np.full(b - a, k)); ci.append(C.tok[a:b].astype(np.int64))
        M = sp.csr_matrix((np.ones(sum(map(len, ci)), np.float32), (np.concatenate(ri), np.concatenate(ci))), shape=(len(rows), C.V))
        return (M[:, self.SP] > 0).astype(np.float32).tocsr()

    def encode(self, row, tok=None, cnt=None):
        if tok is not None:
            self.cx.ov.cur = (tok, cnt)
        x = self.cx.enc.encode(int(row))
        self.cx.ov.cur = None
        return x

    def sample(self, row):
        """一个样本：原始 token 和读数、原样编码、编码后留下的种（按丰度从高到低）。"""
        C = self.cx.C
        tok, cnt = self.cx.ov.orig(int(row))
        x = self.encode(row)
        ids = x["id"][x["is_tax"]]
        return dict(row=int(row), tok=tok.astype(np.int64), cnt=cnt.astype(np.int64), sp=ids[C.is_species[ids]])

    def control(self, q, a, b):
        c = self.cfg
        spc = self.col[q["sp"]]
        ra = int(np.where(spc == a)[0][0])
        ok = (spc != a) & (spc != b) & (self.GEN[spc] != self.GEN[b]) & (np.abs(self.phi[spc, b]) < c["control_max_abs_phi"])
        k = np.where(ok)[0]
        if not len(k):
            return None
        k = k[np.argmin(np.abs(k - ra))]
        return int(spc[k]) if abs(int(k) - ra) <= c["control_rank_window"] else None

    @torch.no_grad()
    def logp(self, model, items, pos, tcol, chunk=128):
        """每个输入在 pos 位置上、目标种 tcol 的 log 概率（只在种 token 上归一）。"""
        dev, out = self.cx.dev, np.zeros(len(items), np.float64)
        for s in range(0, len(items), chunk):
            b = {k: v.to(dev) for k, v in collate(items[s:s + chunk]).items()}
            lg = model.tok_head(model(b)).float()
            n = lg.shape[0]
            p = lg[torch.arange(n, device=dev), torch.as_tensor(pos[s:s + chunk], device=dev)][:, self.SP_t].log_softmax(-1)
            out[s:s + n] = p[torch.arange(n, device=dev), torch.as_tensor(tcol[s:s + chunk], device=dev)].cpu().numpy()
        return out

    def knockout(self, triples, models, dropgenus):
        """triples: (样本, A, B, C)，A/B/C 是种的列号。返回 {模型: [n, 3]}，三列 = 完整、删 A、删 C。"""
        C, items, pos = self.cx.C, [], []
        for q, a, b, c in triples:
            base = C.is_species[q["tok"]] if dropgenus else np.ones(len(q["tok"]), bool)
            for rm in (-1, self.SP[a], self.SP[c]):
                m = base & (q["tok"] != rm)
                x = self.encode(q["row"], q["tok"][m], q["cnt"][m])
                p = int(np.where(x["id"] == self.SP[b])[0][0])
                y = dict(x, id=x["id"].copy()); y["id"][p] = self.cx.enc.mask_id
                items.append(y); pos.append(p)
        tcol = np.repeat([t[2] for t in triples], 3)
        return {k: self.logp(m, items, pos, tcol).reshape(-1, 3) for k, m in models}

    def stats(self, lp, sid):
        """sid：每一组属于哪个样本。区间用按样本重抽的自助法；检验先在样本内取平均，再做配对的符号秩检验（单侧）。"""
        dA, dC = lp[:, 0] - lp[:, 1], lp[:, 0] - lp[:, 2]
        _, inv = np.unique(sid, return_inverse=True)
        k = inv.max() + 1
        agg = lambda v: np.bincount(inv, v, k)
        cnt, sA, sC, sG = agg(np.ones(len(dA))), agg(dA), agg(dC), agg((dA > dC).astype(float))
        g = np.random.default_rng(self.cfg["seed"])
        bi = g.integers(0, k, (self.cfg["n_boot"], k))
        nb = cnt[bi].sum(1)
        ci = lambda s: [float(x) for x in np.quantile(s[bi].sum(1) / nb, [0.025, 0.975])]
        d = sA / cnt - sC / cnt
        w = float(wilcoxon(d, alternative="greater")[1]) if (d != 0).any() else 1.0
        return dict(n=int(len(dA)), n_samples=int(k), mean_fall_partner=float(dA.mean()), mean_fall_control=float(dC.mean()),
                    ci_partner=ci(sA), ci_control=ci(sC), median_fall_partner=float(np.median(dA)), median_fall_control=float(np.median(dC)),
                    share_partner_gt_control=float((dA > dC).mean()), ci_share=ci(sG), wilcoxon_p=w,
                    mean_p_full=float(np.exp(lp[:, 0]).mean()), mean_p_no_partner=float(np.exp(lp[:, 1]).mean()),
                    mean_p_no_control=float(np.exp(lp[:, 2]).mean()))

    def general(self, rows, models, arr, tag):
        c, rng = self.cfg, np.random.default_rng(self.cfg["seed"])
        trip, sid, n_s = [], [], 0
        for r in rng.permutation(rows):
            q = self.sample(r)
            if len(q["sp"]) < c["min_species"]:
                continue
            n_s += 1
            spc = self.col[q["sp"]]
            for b in rng.permutation(spc[self.prev[spc] >= c["min_prev_target"]])[:c["targets_per_sample"]]:
                o = spc[(spc != b) & (self.GEN[spc] != self.GEN[b])]
                if not len(o):
                    continue
                a = int(o[np.argmax(self.phi[o, b])])
                if self.phi[a, b] < c["partner_min_phi"]:
                    continue
                cc = self.control(q, a, int(b))
                if cc is not None:
                    trip.append((q, a, int(b), cc)); sid.append(q["row"])
            if n_s == c["n_samples"]:
                break
        sid = np.array(sid)
        phiAB = np.array([self.phi[a, b] for _, a, b, _ in trip])
        phiCB = np.array([self.phi[cc, b] for _, _, b, cc in trip])
        out = {"n_samples_drawn": int(n_s), "n_cases": int(len(trip)), "n_samples_with_case": int(len(set(sid.tolist()))),
               "phi_partner_median": float(np.median(phiAB)), "phi_control_median": float(np.median(phiCB))}
        for dg in (False, True):
            key = "genus_removed" if dg else "genus_visible"
            out[key] = {}
            for k, lp in self.knockout(trip, models, dg).items():
                r = self.stats(lp, sid)
                r["rho_fall_vs_phi"] = float(spearmanr(lp[:, 0] - lp[:, 1], phiAB)[0])
                out[key][k] = r
                if not dg:
                    arr[f"d__{tag}__{k}"] = lp
                print(f"d {tag} {key:14s} {k:9s} n {r['n']}  fall partner {r['mean_fall_partner']:+.3f} control {r['mean_fall_control']:+.3f}  "
                      f"partner > control {r['share_partner_gt_control']:.3f}  p {r['wilcoxon_p']:.2g}", flush=True)
        return out

    def red(self, rows, models, arr, tag):
        c, cx = self.cfg, self.cx
        P = self.presence(rows)
        toks = {n: int(self.col[cx.mk_main[n]]) for n in c["red"]}
        out = {}
        for an, a in toks.items():
            for bn, b in toks.items():
                if a == b:
                    continue
                both = np.asarray(rows)[np.asarray(P[:, a].multiply(P[:, b]).todense()).ravel() > 0]
                both = np.random.default_rng(c["seed"] + 1).permutation(both)[:c["red_max_samples"]]
                tr = []
                for r in both:
                    q = self.sample(r)
                    if self.SP[a] in q["sp"] and self.SP[b] in q["sp"]:
                        cc = self.control(q, a, b)
                        if cc is not None:
                            tr.append((q, a, b, cc))
                key = f"{an} -> {bn}"
                out[key] = {"removed": an, "masked": bn, "n_with_both": int(len(both)), "n": int(len(tr)), "phi": float(self.phi[a, b])}
                if len(tr) < c["red_min_samples"]:
                    print(f"d {tag} red {key}: too few samples ({len(tr)})", flush=True)
                    continue
                sid = np.array([t[0]["row"] for t in tr])
                for dg in (False, True):
                    kk = "genus_removed" if dg else "genus_visible"
                    out[key][kk] = {k: self.stats(lp, sid) for k, lp in self.knockout(tr, models, dg).items()}
                r = out[key]["genus_visible"]["oralfm"]
                print(f"d {tag} red {key:50s} n {r['n']}  fall partner {r['mean_fall_partner']:+.3f} control {r['mean_fall_control']:+.3f}  "
                      f"partner > control {r['share_partner_gt_control']:.3f}  p {r['wilcoxon_p']:.2g}", flush=True)
        return out


def run(cx, pool_rows, cfg, models):
    """主结果用预训练语料里留出的样本（各种口腔部位）；另在图 6 其余各格用的菌斑样本上重做一遍作核对（不画）。"""
    ko, arr = KO(cx, cfg), {}
    res = {"n_train_for_cooccurrence": int(ko.n_train), "n_heldout": int(len(ko.held)),
           "heldout": {"general": ko.general(ko.held, models, arr, "heldout"), "red": ko.red(ko.held, models, arr, "heldout")},
           "plaque_check": {"general": ko.general(np.asarray(pool_rows), models, arr, "plaque"),
                            "red": ko.red(np.asarray(pool_rows), models, arr, "plaque")}}
    return res, arr

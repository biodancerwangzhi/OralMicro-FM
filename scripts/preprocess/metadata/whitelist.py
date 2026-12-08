#!/usr/bin/env python3
"""16S species whitelist: simulate common amplicon regions on eHOMD and find species that are distinct from every other HMT in each region.

  python3 whitelist.py regions --out wl         cut fragments + pairwise alignment within region -> wl/hmt_regions.tsv
  python3 whitelist.py compare --wl wl/whitelist.tsv REF D1 D2 ...
                                                compare table methods with "genus + whitelisted species" tokens
"""
import argparse, csv, gzip, subprocess, sys
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s16"))
from s02_build_tables import read_fasta, load_info  # noqa: E402

REF = ROOT / "data/external/ehomd"
EFA = REF / "HOMD_16S_rRNA_RefSeq_V16.03.fasta"
INFO = REF / "ehomd_V16.03.info.tsv"
TEST = ROOT / "work/bt_test"

# 引物在正义链上的序列（反向引物已取反向互补）
PRIMERS = {
    "27F": "AGAGTTTGATCMTGGCTCAG",
    "338R": "ACTCCTACGGGAGGCAGC",          # GCTGCCTCCCGTAGGAGT
    "341F": "CCTACGGGNGGCWGCAG",
    "534R": "CCAGCAGCCGCGGTAAT",           # ATTACCGCGGCTGCTGG
    "515F": "GTGYCAGCMGCCGCGGTAA",
    "806R": "ATTAGAWACCCBNGTAGTCC",        # GGACTACNVGGGTWTCTAAT
    "805R": "GGATTAGATACCCBDGTAGTC",       # GACTACHVGGGTATCTAATCC
    "926R": "AAACTYAAAKRAATTGRCGG",        # CCGYCAATTYMTTTRAGTTT
}
# 区域：(正向引物, 反向引物, 截取长度)；截取长度模拟单端短读（None = 整个扩增子）
REGIONS = {
    "V1V2": ("27F", "338R", None),
    "V1V3": ("27F", "534R", None),
    "V3V4": ("341F", "805R", None),
    "V4": ("515F", "806R", None),
    "V4_150": ("515F", "806R", 150),
    "V4V5": ("515F", "926R", None),
    "V3V5": ("341F", "926R", None),
}
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
         "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
BIT = {"A": 1, "C": 2, "G": 4, "T": 8}
MAX_MM = 3


def enc(s):
    return np.array([BIT.get(c, 0) for c in s], dtype=np.uint8)


def primer_mask(p):
    return np.array([sum(BIT[c] for c in IUPAC[x]) for x in p], dtype=np.uint8)


def find(seq_bits, pm):
    """最少错配的位置（≤MAX_MM），返回起点或 -1。"""
    L, k = len(seq_bits), len(pm)
    if L < k:
        return -1
    mm = np.zeros(L - k + 1, dtype=np.int16)
    for j in range(k):
        mm += (seq_bits[j:L - k + 1 + j] & pm[j]) == 0
    i = int(mm.argmin())
    return i if mm[i] <= MAX_MM else -1


def regions(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = load_info(INFO)
    pms = {k: primer_mask(v) for k, v in PRIMERS.items()}
    seqs = [(h.split()[0], s.upper().replace("U", "T")) for h, s in read_fasta(EFA)]
    hmt_of = {sid: info[sid]["hmt"] for sid, _ in seqs}
    hmeta = {r["hmt"]: (r["genus"], r["species"]) for r in info.values()}
    nref = Counter(hmt_of.values())
    res = {h: {} for h in nref}               # hmt -> region -> (max_other_id, nearest)
    for reg, (fw, rv, trunc) in REGIONS.items():
        frag2h = defaultdict(set)
        for sid, s in seqs:
            b = enc(s)
            i = find(b, pms[fw])
            if i < 0:
                continue
            st = i + len(PRIMERS[fw])
            j = find(b[st:], pms[rv])
            if j < 0:
                continue
            f = s[st:st + j]
            if trunc:
                f = f[:trunc]
            if len(f) >= 50 and "N" not in f:
                frag2h[f].add(hmt_of[sid])
        frags = list(frag2h)
        fa, b6 = out / f"{reg}.fa", out / f"{reg}.b6"
        with open(fa, "w") as fo:
            fo.writelines(f">f{i}\n{s}\n" for i, s in enumerate(frags))
        subprocess.run(["vsearch", "--usearch_global", fa, "--db", fa, "--self", "--id", "0.9",
                        "--strand", "plus", "--maxaccepts", "100", "--maxrejects", "200",
                        "--userout", b6, "--userfields", "query+target+id",
                        "--threads", a.threads], check=True, capture_output=True)
        best = {}                                  # hmt -> (id, nearest hmt)
        for f, hs in frag2h.items():
            for h in hs:
                if len(hs) > 1:                    # 片段与其他 HMT 完全相同
                    other = sorted(hs - {h})[0]
                    best[h] = max(best.get(h, (0, "")), (100.0, other))
                else:
                    best.setdefault(h, (0.0, ""))
        for line in open(b6):
            q, t, pid = line.rstrip("\n").split("\t")
            hq, ht = frag2h[frags[int(q[1:])]], frag2h[frags[int(t[1:])]]
            for h in hq:
                others = ht - {h}
                if others:
                    best[h] = max(best.get(h, (0, "")), (float(pid), sorted(others)[0]))
        for h, v in best.items():
            res[h][reg] = v
        print(f"{reg}: {sum(len(v) for v in frag2h.values())} fragment-HMT pairs, "
              f"{len(frags)} unique fragments, covering {len(best)}/{len(nref)} HMT", flush=True)
    regs = list(REGIONS)
    with open(out / "hmt_regions.tsv", "w") as fo:
        fo.write("\t".join(["hmt", "genus", "species", "n_refs", "n_regions", "worst_id"] +
                           [f"{r}_id" for r in regs] + [f"{r}_nearest" for r in regs]) + "\n")
        for h in sorted(nref, key=lambda x: int(x.split("-")[1])):
            ids = [res[h][r][0] for r in regs if r in res[h]]
            near = [hmeta.get(res[h][r][1], ("", ""))[1] if r in res[h] else "" for r in regs]
            fo.write("\t".join(map(str, [h, *hmeta[h], nref[h], len(ids),
                                         max(ids) if ids else ""] +
                                   [res[h][r][0] if r in res[h] else "" for r in regs] +
                                   near)) + "\n")
    wl = []
    for r in csv.DictReader(open(out / "hmt_regions.tsv"), delimiter="\t"):
        if (r["species"] and int(r["n_regions"]) >= a.min_regions
                and float(r["worst_id"]) <= a.max_id):
            wl.append(r)
    with open(out / "whitelist.tsv", "w") as fo:
        fo.write("hmt\tgenus\tspecies\tworst_id\tn_regions\n")
        for r in wl:
            fo.write(f"{r['hmt']}\t{r['genus']}\t{r['species']}\t{r['worst_id']}\t{r['n_regions']}\n")
    print(f"Whitelist ({a.min_regions}+ regions, nearest other HMT <= {a.max_id}%): {len(wl)}/{len(nref)} HMT")


# ---------------------------------------------------------------- 方法对比

def tokens(d, wl, hgenus):
    """species_counts → {run: Counter(token)}，token = 白名单 HMT 或属。"""
    c = defaultdict(Counter)
    for r in csv.DictReader(gzip.open(Path(d) / "species_counts.tsv.gz", "rt"), delimiter="\t"):
        h = r["hmt"]
        if h in wl:
            tok = "S:" + h
        else:
            g = hgenus.get(h) if h else r["species"].replace(" (unresolved)", "")
            tok = "G:" + (g or "Unassigned")
        c[r["run"]][tok] += int(r["count"])
    return c


def rel(c):
    n = sum(c.values()) or 1
    return {k: v / n for k, v in c.items()}


def spearman(x, y):
    import scipy.stats
    if len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return scipy.stats.spearmanr(x, y)[0]


def compare(a):
    wl = {r["hmt"]: r for r in csv.DictReader(open(a.wl), delimiter="\t")}
    info = load_info(INFO)
    hgenus = {r["hmt"]: r["genus"] for r in info.values()}
    ref = tokens(a.ref, wl, hgenus)
    runs = sorted(ref)
    rref = {r: rel(ref[r]) for r in runs}
    # 参考中丰度最高的白名单种
    mean = Counter()
    for r in runs:
        for k, v in rref[r].items():
            if k.startswith("S:"):
                mean[k] += v / len(runs)
    top = [k for k, _ in mean.most_common(a.top)]
    print(f"Whitelist {len(wl)} HMT; whitelisted species share of reads in reference "
          f"{100 * sum(mean.values()):.1f}% (mean of 52 runs)")
    for d in a.dirs:
        tab = tokens(d, wl, hgenus)
        bcs, wl_frac = [], 0.0
        for r in runs:
            x, y = rref[r], rel(tab.get(r, Counter()))
            bcs.append(sum(abs(x.get(k, 0) - y.get(k, 0)) for k in set(x) | set(y)) / 2)
            wl_frac += sum(v for k, v in y.items() if k.startswith("S:")) / len(runs)
        bcs.sort()
        print(f"\n== {Path(d).name}: genus+whitelist BC median {bcs[len(bcs) // 2]:.3f} max {bcs[-1]:.3f}; "
              f"whitelisted species share of reads {100 * wl_frac:.1f}%")
        print("  species\tref_mean%\tmethod_mean%\tSpearman\tdetect_agree(ref_only/method_only)")
        for k in top:
            xs = [rref[r].get(k, 0) for r in runs]
            ys = [rel(tab.get(r, Counter())).get(k, 0) for r in runs]
            only_ref = sum(1 for x, y in zip(xs, ys) if x > 0 and y == 0)
            only_me = sum(1 for x, y in zip(xs, ys) if y > 0 and x == 0)
            both = sum(1 for x, y in zip(xs, ys) if x > 0 and y > 0)
            print(f"  {wl[k[2:]]['species']} ({k[2:]})\t{100 * np.mean(xs):.2f}\t{100 * np.mean(ys):.2f}"
                  f"\t{spearman(xs, ys):.2f}\t{both}({only_ref}/{only_me})")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("regions")
    r.add_argument("--out", required=True)
    r.add_argument("--threads", default="8")
    r.add_argument("--max-id", type=float, default=98.5)
    r.add_argument("--min-regions", type=int, default=5)
    c = sub.add_parser("compare")
    c.add_argument("--wl", required=True)
    c.add_argument("--top", type=int, default=20)
    c.add_argument("ref")
    c.add_argument("dirs", nargs="+")
    a = p.parse_args()
    {"regions": regions, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()

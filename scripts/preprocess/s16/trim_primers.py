#!/usr/bin/env python3
"""Trim primers and adapters from derep sequences (before table building; primers detected per table unit).

stream_pipeline does not trim primers/adapters; derep keeps full sequences and size, so this is done at table building:
  1. Sample: for each unit, take high-abundance sequences from several runs and measure the detection rate
     (size-weighted) of common 16S primers at the 5' end (first WIN bp) and their reverse complements at the
     3' end (last WIN bp); only primers with rate >= MIN_FRAC are trimmed.
     Only primers actually used by the unit are trimmed, so other primer sites matching inside a sequence by
     chance are not cut. Forward and reverse primers are both tried at 5'/3', so studies sequenced on the
     minus strand (e.g. 454 reverse primer) are also detected.
  2. Trim: Illumina adapter (AGATCGGAAGAGC in full, or >=10 bp partial at the end) is cut where it starts;
     3' primer reverse complement is cut from the match start; 5' primer (possibly preceded by barcode/linker)
     is cut to the match end. Matching uses exact IUPAC match on the primer's 3' CORE bp; if not found, check
     whether the sequence starts with the whole primer (<=2 mismatches). Sequences shorter than MIN_LEN after
     trimming are dropped.
Usage (check detection for one study):
  python3 scripts/preprocess/s16/trim_primers.py /mnt/data/oralfm/w16/16S RUN1 RUN2 ...
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

VERSION = "trim1"          # 改了引物表或规则就升级，建表单元会全部重建
WIN = 60
CORE = 15
MIN_FRAC = 0.2
MIN_LEN = 50
ADAPTER = "AGATCGGAAGAGC"
ADAPTER_MIN = 10

# 常见 16S 扩增引物（5'→3'）。名字只用于记录。
PRIMERS = {
    "27F": "AGAGTTTGATYMTGGCTCAG",
    "338F": "ACTCCTACGGGAGGCAGCAG",
    "341F": "CCTACGGGNGGCWGCAG",
    "341F-b": "CCTAYGGGRBGCASCAG",
    "515F": "GTGYCAGCMGCCGCGGTAA",
    "799F": "AACMGGATTAGATACCCKG",
    "967F": "CAACGCGAAGAACCTTACC",
    "338R": "TGCTGCCTCCCGTAGGAGT",
    "534R": "ATTACCGCGGCTGCTGG",
    "806R": "GGACTACNNGGGTWTCTAAT",
    "785R": "GACTACHVGGGTATCTAATCC",
    "907R": "CCGYCAATTYMTTTRAGTTT",
    "1193R": "ACGTCATCCCCACCTTCC",
    "1391R": "GACGGGCGGTGTGTRCA",
    "1492R": "GGTTACCTTGTTACGACTT",
}

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
         "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
_COMP = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


def rc(s):
    return s.translate(_COMP)[::-1]


def _rx(p):
    return re.compile("".join(f"[{IUPAC[c]}]" if len(IUPAC[c]) > 1 else c for c in p))


# 5' 用引物 3' 端 CORE bp（延伸端，最保守）；3' 用反向互补的前 CORE bp
P5 = {k: (_rx(v[-CORE:]), [set(IUPAC[c]) for c in v], len(v)) for k, v in PRIMERS.items()}
P3 = {k: _rx(rc(v)[:CORE]) for k, v in PRIMERS.items()}


def _head_match(seq, sets, maxmm=2):
    if len(seq) < len(sets):
        return False
    mm = 0
    for c, s in zip(seq, sets):
        if c not in s:
            mm += 1
            if mm > maxmm:
                return False
    return True


# 完整接头出现在任意位置，或接头前 ADAPTER_MIN..len-1 bp 出现在末尾；
# 两者都有时完整接头一定更靠前，search 取最左匹配，与逐个判断结果相同
_ADAPTER_RX = re.compile(ADAPTER + "|" + "|".join(
    ADAPTER[:k] + r"\Z" for k in range(len(ADAPTER) - 1, ADAPTER_MIN - 1, -1)))


def cut_adapter(seq):
    m = _ADAPTER_RX.search(seq)
    return seq[:m.start()] if m else seq


def find5(seq, name, fuzzy=True):
    """返回 5' 引物结束位置，没找到返回 -1。fuzzy=False 只用 CORE 精确匹配（识别时用，快）。"""
    rx, sets, n = P5[name]
    m = rx.search(seq, 0, WIN)
    if m:
        return m.end()
    return n if fuzzy and _head_match(seq, sets) else -1


def find3(seq, name):
    """返回 3' 端引物反向互补的起点，没找到返回 -1。"""
    st = max(0, len(seq) - WIN)
    m = P3[name].search(seq, st)
    return m.start() if m else -1


# 互相重叠的引物（同一位点的变体）。同一单元每族只选一个，否则同一研究里一部分 read
# 按 A 切、一部分按 B 切，长度不齐。806R 与 785R 的位点差 2 bp：用 806R 时模板上的 GG
# 让 785R 也命中约一半 read，所以族内按检出率选，接近（≥ TIE×最高）时选切得多的那个。
FAMILIES = [("338F", "341F", "341F-b"), ("806R", "785R")]
TIE = 0.95


def _family(k):
    return next((f for f in FAMILIES if k in f), (k,))


def _pick(frac, sample, side):
    """frac ≥ MIN_FRAC 的引物，每族一个，按检出率降序。"""
    cand = [k for k, v in frac.items() if v >= MIN_FRAC]
    out = []
    for fam in dict.fromkeys(_family(k) for k in cand):
        ks = [k for k in cand if k in fam]
        top = max(frac[k] for k in ks)
        ties = [k for k in ks if frac[k] >= TIE * top]
        if len(ties) > 1:
            def removed(k):
                n = 0
                for s, _ in sample[:2000]:
                    j = find5(s, k, fuzzy=False) if side == 5 else find3(s, k)
                    if j >= 0:
                        n += j if side == 5 else len(s) - j
                return n
            out.append(max(ties, key=removed))
        else:
            out.append(max(ks, key=lambda k: frac[k]))
    return sorted(out, key=lambda k: -frac[k])


def detect(sample):
    """sample: [(seq, size)] → {"p5": [...], "p3": [...], "frac5": {}, "frac3": {}, "adapter": frac}"""
    # 不同 run 的高丰度序列大量重复，先合并；检出率只要过 MIN_FRAC，CORE 精确匹配足够，
    # 不做逐碱基容错比对（那一步占识别耗时的大半）
    agg = defaultdict(int)
    for s, n in sample:
        agg[s] += n
    tot = sum(agg.values()) or 1
    f5, f3, fa = defaultdict(int), defaultdict(int), 0
    for s, n in agg.items():
        s2 = cut_adapter(s)
        if len(s2) < len(s):
            fa += n
        for k in PRIMERS:
            if find5(s2, k, fuzzy=False) >= 0:
                f5[k] += n
            if find3(s2, k) >= 0:
                f3[k] += n
    fr5 = {k: v / tot for k, v in f5.items() if v / tot >= 0.01}
    fr3 = {k: v / tot for k, v in f3.items() if v / tot >= 0.01}
    sample = [(cut_adapter(s), n) for s, n in sample]
    return {"version": VERSION, "p5": _pick(fr5, sample, 5), "p3": _pick(fr3, sample, 3),
            "frac5": {k: round(v, 4) for k, v in sorted(fr5.items())},
            "frac3": {k: round(v, 4) for k, v in sorted(fr3.items())},
            "adapter": round(fa / tot, 4), "sample_reads": tot}


class Trimmer:
    """带缓存的 trim：同一条序列在单元内多个 run 里反复出现，只切一次。"""

    def __init__(self, plan, max_cache=4_000_000):
        self.plan, self.max_cache, self.cache = plan, max_cache, {}
        # 没识别出引物时只切接头
        self.fn = trim if plan["p5"] or plan["p3"] else _adapter_only

    def __call__(self, seq):
        t = self.cache.get(seq, 0)
        if t == 0:
            t = self.fn(seq, self.plan)
            if len(self.cache) >= self.max_cache:
                self.cache.clear()
            self.cache[seq] = t
        return t


def _adapter_only(seq, plan):
    seq = cut_adapter(seq)
    return seq if len(seq) >= MIN_LEN else None


def trim(seq, plan):
    """按 detect 的结果切一条序列；太短返回 None。"""
    seq = cut_adapter(seq)
    for k in plan["p3"]:
        j = find3(seq, k)
        if j >= 0:
            seq = seq[:j]
            break
    for k in plan["p5"]:
        j = find5(seq, k)
        if j >= 0:
            seq = seq[j:]
            break
    return seq if len(seq) >= MIN_LEN else None


def sample_runs(runs, derep_dir, read_fasta, size_of, max_runs=50, per_run=2000):
    """derep 文件按丰度降序，取每个 run 前 per_run 条。"""
    out = []
    step = max(1, len(runs) // max_runs)
    for run in runs[::step][:max_runs]:
        p = Path(derep_dir) / f"{run}.derep.fa.gz"
        if not p.exists():
            continue
        for i, (h, s) in enumerate(read_fasta(p)):
            if i >= per_run:
                break
            out.append((s, size_of(h)))
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from s02_build_tables import read_fasta, size_of
    d, runs = sys.argv[1], sys.argv[2:]
    smp = sample_runs(runs, d, read_fasta, size_of)
    plan = detect(smp)
    kept = sum(n for s, n in smp if trim(s, plan))
    plan["kept_frac"] = round(kept / (plan["sample_reads"] or 1), 4)
    print(json.dumps(plan, ensure_ascii=False))

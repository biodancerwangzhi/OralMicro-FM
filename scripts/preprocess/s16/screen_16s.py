#!/usr/bin/env python3
"""16S check: align each run's most abundant unique sequences to eHOMD and decide whether it is bacterial 16S.

Region inference only checks where a sequence lands on E. coli 16S, so 18S V9, ITS etc. also get a region.
Here the read-weighted fraction with >=80% identity to eHOMD (frac_16s) is computed: bacterial 16S is
usually > 0.9; 18S is about 52% identity, frac_16s ~ 0. The weighted median length is also recorded, used
to group runs by length when building tables.

Output TSV (appended; runs already present are skipped): run, n_uniq, reads_used, frac_16s, mean_id, median_len

Usage:
  python3 scripts/preprocess/s16/screen_16s.py --indir /mnt/data/oralfm/w16/16S --threads 22
"""
import argparse
import csv
import gzip
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import EHOMD, META as META_STD  # noqa: E402
DEFAULT_OUT = META_STD / "run_16s_screen.tsv"
DEFAULT_REF = EHOMD / "HOMD_16S_rRNA_RefSeq_V16.03.fasta"
FIELDS = ["run", "n_uniq", "reads_used", "frac_16s", "mean_id", "median_len"]
MIN_ID = 80.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def top_uniques(path, top):
    """derep 文件按丰度降序（vsearch 默认），取前 top 条 → [(size, seq)]"""
    out, size, seq = [], 0, []
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                line = line.rstrip()
                if line.startswith(">"):
                    if seq:
                        out.append((size, "".join(seq)))
                        if len(out) >= top:
                            return out
                    size = next((int(x[5:]) for x in line.split(";") if x.startswith("size=")), 1)
                    seq = []
                elif line:
                    seq.append(line)
        if seq and len(out) < top:
            out.append((size, "".join(seq)))
    except (OSError, EOFError):
        pass
    return out


def wmedian(pairs):
    """[(weight, value)] 的加权中位数"""
    pairs = sorted(pairs, key=lambda x: x[1])
    half, acc = sum(w for w, _ in pairs) / 2, 0
    for w, v in pairs:
        acc += w
        if acc >= half:
            return v
    return 0


def load_screen(path):
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["run"]: {"reads_used": int(r["reads_used"]), "frac_16s": float(r["frac_16s"]),
                           "mean_id": float(r["mean_id"]), "median_len": int(r["median_len"])}
                for r in csv.DictReader(f, delimiter="\t")}


def screen_runs(runs, derep_dir, ref, out_tsv, threads, top=50, vsearch="vsearch", chunk=2000):
    """筛查 runs，结果追加到 out_tsv，返回 {run: 结果}"""
    out_tsv = Path(out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_tsv.exists()
    res = {}
    with open(out_tsv, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS, delimiter="\t")
        if new_file:
            w.writeheader()
        for i in range(0, len(runs), chunk):
            part = runs[i:i + chunk]
            with ThreadPoolExecutor(8) as ex:
                seqs = dict(zip(part, ex.map(lambda r: top_uniques(Path(derep_dir) / f"{r}.derep.fa.gz", top), part)))
            with tempfile.TemporaryDirectory() as td:
                qfa, b6 = Path(td) / "q.fa", Path(td) / "hits.tsv"
                with open(qfa, "w") as fq:
                    for r, us in seqs.items():
                        for j, (_, s) in enumerate(us):
                            fq.write(f">{r}|{j}\n{s}\n")
                ids = {}
                if qfa.stat().st_size:
                    p = subprocess.run([vsearch, "--usearch_global", str(qfa), "--db", str(ref), "--id", "0.6",
                                        "--strand", "both", "--maxaccepts", "1", "--maxrejects", "8",
                                        "--userout", str(b6), "--userfields", "query+id",
                                        "--threads", str(threads), "--quiet"],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if p.returncode:
                        raise RuntimeError(f"vsearch exit {p.returncode}: {p.stderr[-500:]}")
                    with open(b6) as f:
                        for line in f:
                            q, pid = line.rstrip("\n").split("\t")
                            ids[q] = float(pid)
            for r, us in seqs.items():
                tot = sum(sz for sz, _ in us)
                hit = [(sz, ids.get(f"{r}|{j}", 0.0)) for j, (sz, _) in enumerate(us)]
                row = {"run": r, "n_uniq": len(us), "reads_used": tot,
                       "frac_16s": round(sum(sz for sz, pid in hit if pid >= MIN_ID) / tot, 4) if tot else 0.0,
                       "mean_id": round(sum(sz * pid for sz, pid in hit) / tot, 2) if tot else 0.0,
                       "median_len": wmedian([(sz, len(s)) for sz, s in us]) if tot else 0}
                w.writerow(row)
                res[r] = {k: row[k] for k in ("reads_used", "frac_16s", "mean_id", "median_len")}
            fo.flush()
            log(f"screen {min(i + chunk, len(runs))}/{len(runs)}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", type=Path, required=True, help="dir with *.derep.fa.gz")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--top", type=int, default=50, help="number of most abundant unique sequences per run")
    a = ap.parse_args()
    done = load_screen(a.out)
    runs = sorted(p.name[:-len(".derep.fa.gz")] for p in a.indir.glob("*.derep.fa.gz"))
    todo = [r for r in runs if r not in done]
    log(f"{len(runs)} derep files, screened {len(runs) - len(todo)}, to screen {len(todo)}")
    res = screen_runs(todo, a.indir, a.ref, a.out, a.threads, a.top)
    allr = {**done, **res}
    bins = [0, 0.1, 0.5, 0.9, 1.01]
    cnt = [sum(1 for v in allr.values() if v["reads_used"] and lo <= v["frac_16s"] < hi)
           for lo, hi in zip(bins, bins[1:])]
    log(f"empty {sum(1 for v in allr.values() if not v['reads_used'])}; frac_16s "
        + ", ".join(f"[{lo},{hi}) {c}" for lo, hi, c in zip(bins, bins[1:], cnt)))


if __name__ == "__main__":
    sys.exit(main())

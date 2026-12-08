"""图 1 panel e 数据准备：口腔覆盖率。LAN 上跑，输出 JSON。env fm-bench。

三组数据：
1. 词表覆盖（读数加权）：通用模型的属级词表能覆盖 bench 多少读数。
2. 序列覆盖：MicrobeAtlas MAPref 的 97%/99% OTU 能比对多少读数（来自已有的 coverage.out）。
3. 样本覆盖：MGnify 发布表覆盖多少评测样本。

usage: python f01_whyoral_coverage_prep.py
"""
import json, os, re
import numpy as np
import scipy.sparse as sp
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B = os.path.expanduser("~/OralMicro-FM/bench")
BD = bench_data(B)
OUT = os.path.join(B, "../runs_paper/f01")

bench_runs = open(f"{BD}/tasks/all_runs.txt").read().split()
n_runs = len(bench_runs)

genus_c = sp.load_npz(f"{BD}/feat/genus_counts.npz").tocsr()
genus_names = open(f"{BD}/feat/genus_names.txt").read().strip().split("\n")
genus_total = float(genus_c.sum())

# --- 1. vocab coverage ---

def mgm_genera():
    path = os.path.expanduser("~/OralMicro-FM/models/external/MGM/mgm/resources/phylogeny.csv")
    out = set()
    with open(path) as f:
        for line in f:
            if line.startswith("#"): continue
            name = line.split(",")[0].strip()
            out.add(name[3:] if name.startswith("g__") else name)
    return out

def waypoint_genera():
    path = os.path.expanduser("~/OralMicro-FM/models/external/Waypoint_hf/Waypoint-170m/vocab.json")
    vocab = json.load(open(path))
    return set(k[3:] for k in vocab if k.startswith("g__"))

def read_coverage(genera_set):
    idx = [i for i, g in enumerate(genus_names) if g in genera_set]
    reads = float(genus_c[:, idx].sum()) if idx else 0
    return {"genera_matched": len(idx), "genera_total": len(genus_names),
            "reads_frac": reads / genus_total}

vocab = {}
vocab["MGM"] = read_coverage(mgm_genera())
vocab["Waypoint"] = read_coverage(waypoint_genera())

# --- 2. sequence coverage from coverage.out ---

cov_file = "/mnt/data/oralfm/microbeatlas/map/coverage.out"
seq_cov = {}
with open(cov_file) as f:
    for line in f:
        m = re.match(r"id>=(\d+): mean per run ([\d.]+) median ([\d.]+) pooled ([\d.]+)", line)
        if m:
            lvl = m.group(1)
            seq_cov[f"otu{lvl}_mean"] = float(m.group(2))
            seq_cov[f"otu{lvl}_median"] = float(m.group(3))
            seq_cov[f"otu{lvl}_pooled"] = float(m.group(4))

# --- 3. sample coverage ---

mgnify_runs = set(open(f"{bench_data(B + '/mgnify')}/feat/runs.txt").read().strip().split())
mg_found = sum(1 for r in bench_runs if r in mgnify_runs)
mgnify = {"found": mg_found, "total": n_runs, "frac": mg_found / n_runs}

result = {
    "bench_runs": n_runs,
    "vocab": vocab,
    "seq_coverage": seq_cov,
    "mgnify_sample": mgnify,
}

os.makedirs(OUT, exist_ok=True)
out_path = os.path.join(OUT, "f01_coverage.json")
json.dump(result, open(out_path, "w"), indent=1)
print(f"wrote {out_path}")
for k, v in result.items():
    print(f"  {k}: {v}")

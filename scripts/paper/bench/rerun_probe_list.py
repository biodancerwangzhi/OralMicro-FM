"""Re-run probe.py jobs named in a list of result files (one <tag>.json per line), e.g. after the grp folds change.
The old files must already be moved away (probe.py skips existing results).
usage: rerun_probe_list.py LIST [--jobs 12]
"""
import re, sys, argparse
from joblib import Parallel, delayed
from probe import run_job

ap = argparse.ArgumentParser(); ap.add_argument("list"); ap.add_argument("--jobs", type=int, default=12)
a = ap.parse_args()
jobs = []
for line in open(a.list).read().split():
    tag = line[:-5] if line.endswith(".json") else line
    p = tag.split("__")
    feat = p[0].replace("-", ":", 1) if p[0].startswith("emb-") else p[0].replace("-", ":")
    frac, seed = None, 0
    if len(p) > 4:
        m = re.fullmatch(r"f([0-9.]+)s(\d+)", p[4]); frac, seed = float(m[1]), int(m[2])
    jobs.append((feat, p[1], p[2], p[3], frac, seed))
print(f"{len(jobs)} jobs", flush=True)
nj = lambda l: a.jobs if l == "lr" else max(1, a.jobs // 4)
for learner in sorted({j[1] for j in jobs}):
    js = [j for j in jobs if j[1] == learner]
    for tag, r in Parallel(n_jobs=nj(learner))(delayed(run_job)(*j) for j in js):
        print(tag, r, flush=True)
print("all done", flush=True)

"""Compare grp-split probe scores before (backup_predup_20261030/probe_stale) and after the dup-group fold fix."""
import json, glob, os, pandas as pd
B = os.path.expanduser("~/OralMicro-FM/bench")
M = {"auroc", "macro_f1", "mae"}
def load(d):
    r = {}
    for f in glob.glob(f"{d}/*__grp.json") + glob.glob(f"{d}/*__loso.json"):
        j = json.load(open(f)); k = [m for m in M if m in j][0]
        r[os.path.basename(f)[:-5]] = (j["feat"], j["learner"], j["task"], j["split"], k, j[k], j.get("auroc_within_study_mean"))
    return r
old, new = load(f"{B}/backup_predup_20261030/probe_stale"), load(f"{B}/results/probe")
rows = [dict(feat=o[0], learner=o[1], task=o[2], split=o[3], metric=o[4], old=o[5], new=new[t][5],
             wold=o[6], wnew=new[t][6]) for t, o in old.items() if t in new]
d = pd.DataFrame(rows); d["delta"] = d.new - d.old
d.to_csv(f"{B}/results/predup_compare.tsv", sep="\t", index=False)
lr = d[(d.learner == "lr") & (d.split == "grp")]
print(lr.pivot_table(index="feat", columns="task", values="delta").round(3).to_string())
print("\nnew lr grp scores")
print(lr.pivot_table(index="feat", columns="task", values="new").round(3).to_string())
print("\nmean delta by task (lr grp):"); print(lr.groupby("task").delta.agg(["mean", "min", "max", "count"]).round(3).to_string())

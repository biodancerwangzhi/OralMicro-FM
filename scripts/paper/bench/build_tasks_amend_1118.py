"""A1 OralBench v0: define tasks, dedupe, cap per study, freeze splits.

Input:  BENCH_DIR/data/run_meta_joined.parquet  (dev/explore_labels.py for our tables, mg_fetch_tax.py for MGnify)
Output: BENCH_DIR/data/tasks/{task}.tsv  (run, study, sample, subject, y, fold_grp, fold_grp1..4, fold_rand, ...)
        BENCH_DIR/data/tasks/summary.tsv, all_runs.txt
fold_grp uses SEED and is the frozen main split; fold_grp1..4 use SEED+1..4 (probe variance over partitions).
Tasks with <5 studies get one fold per study.
Grouped folds use `split_group`: the study, or the merged group from data/dup_groups.tsv when studies share re-uploaded data.
"""
import numpy as np, pandas as pd, os, sys
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, GroupKFold, KFold
from benchlib import B, BD, TASKS_DIR as OUT, SEED, N_FOLD_SEEDS
# inclusion rule: >=3 studies; classification: keep classes with >=MIN_CLS runs in >=3 studies, need >=2 such classes; age >=MIN_REG runs
MIN_CLS = int(os.environ.get("BENCH_MIN_CLS", 100)); MIN_REG = int(os.environ.get("BENCH_MIN_REG", 300))

os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(f"{BD}/run_meta_joined.parquet")
d["reads_mapped"] = pd.to_numeric(d.reads_mapped)
# one run per sample (deepest), remove multi-sample runs
d = d.sort_values("reads_mapped", ascending=False).drop_duplicates("sample_accession")
d = d[d.multi_sample_run.fillna("") != "1"]
# a few runs have no study ID; an empty string is read back as NaN and breaks sorting in probe.py.
# "0_no_study" sorts before every real accession, like "", so the fold assignment is unchanged
d["study"] = d.study.fillna("").replace("", "0_no_study")
# studies that re-uploaded the same sequencing data share one split group (make_dup_groups.py)
DUP = f"{BD}/dup_groups.tsv"
grp_of = pd.read_csv(DUP, sep="\t").set_index("study").group if os.path.exists(DUP) else pd.Series(dtype=str)
d["split_group"] = d.study.map(grp_of).fillna(d.study)
d["subject"] = np.where(d.subject_id.fillna("") != "", d.study + ":" + d.subject_id.fillna(""), d.sample_accession)
# one sample per subject per task (earliest by accession) to avoid repeated-measure leakage
rng = np.random.default_rng(SEED)
# 11-18：OralMicro-FM 预训练语料里 split 为 train/val 的 run 不能进下游任务（预训练见过）。
# 疾病任务在抽样之后去掉（先去掉会改变随机抽样，原有任务就变了），再按每个研究每类 >=10 筛研究；其余任务最后断言检查
CORPUS_RUNS = os.environ.get("BENCH_CORPUS_RUNS", os.path.expanduser("~/OralMicro-FM/data/preprocess/corpus/16S_subj_v1/runs.tsv"))
_sp = pd.read_csv(CORPUS_RUNS, sep="\t", usecols=["run", "split"])
SEEN = set(_sp.run[_sp.split.isin(["train", "val"])])

DISEASE = {  # 病名转小写、去首尾空格后再匹配（11-18 修：同一病名大小写或写法不同被漏掉）
    "perio": {"periodontitis", "aggressive periodontitis"},
    "caries": {"dental caries", "severe early childhood caries", "early childhood caries"},
    "gingivitis": {"gingivitis"},
    "oscc": {"oral squamous cell carcinoma", "oral cancer"},
    "ibd": {"crohn's disease", "ulcerative colitis"},
    "covid": {"covid-19", "covid-19 omicron variant"},
    "hiv": {"hiv infection"},
}
# 11-18：covid、oscc 保留冻结版的病名（原样、区分大小写匹配）。修复后新匹配到的病例都在预训练集里，
# 去掉后不增加研究，只会因为重新抽样少掉 run（covid 1206→1151，oscc 丢一个研究），所以不改
EXACT = {"covid": {"covid-19", "COVID-19 Omicron variant"}, "oscc": {"oral squamous cell carcinoma", "oral cancer"}}
# 11-18：PRJNA439281 的对照是暴露于 HIV 但未感染的人，和其他研究的健康对照不是一回事
EXCLUDE_STUDY = {"hiv": {"PRJNA439281"}}
SITES = ["saliva", "tongue", "supragingival_plaque", "subgingival_plaque", "buccal_mucosa"]
CAP_DIS, CAP_SITE, CAP_SEX, CAP_AGE = 300, 150, 150, 200


def cap(df, keys, n):
    r = df.sample(frac=1, random_state=SEED)
    return r[r.groupby(keys).cumcount() < n]


def one_per_subject(df):
    return df.sample(frac=1, random_state=SEED).drop_duplicates("subject")


def add_folds(df, cls):
    df = df.reset_index(drop=True)
    y = df.y.values
    yy = pd.factorize(y)[0] if cls else None
    ng = min(5, df.split_group.nunique())
    for s in range(N_FOLD_SEEDS):
        col = "fold_grp" + (str(s) if s else "")
        if cls:
            g_it = StratifiedGroupKFold(ng, shuffle=True, random_state=SEED + s).split(df, yy, df.split_group)
        else:
            g_it = GroupKFold(ng, shuffle=True, random_state=SEED + s).split(df, groups=df.split_group)
        df[col] = -1
        for k, (_, te) in enumerate(g_it): df.loc[te, col] = k
    r_it = (StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, yy) if cls
            else KFold(5, shuffle=True, random_state=SEED).split(df))
    df["fold_rand"] = -1
    for k, (_, te) in enumerate(r_it): df.loc[te, "fold_rand"] = k
    return df


tasks, rows = {}, []
for t, conds in DISEASE.items():
    cond = d.condition.fillna("")
    hit = cond.isin(EXACT[t]) if t in EXACT else cond.str.strip().str.lower().isin(conds)
    case = d[(d.status == "case") & hit].assign(y=1)
    ctrl = d[d.status == "control"].assign(y=0)
    both = (set(case.study) & set(ctrl.study)) - EXCLUDE_STUDY.get(t, set())
    x = pd.concat([case[case.study.isin(both)], ctrl[ctrl.study.isin(both)]])
    x = one_per_subject(x)
    x = cap(x, ["study", "y"], CAP_DIS)
    x = x[~x.run.isin(SEEN)]
    # keep studies that still have >=10 per class
    ok = x.groupby("study").y.agg(lambda s: min((s == 1).sum(), (s == 0).sum())) >= 10
    tasks[t] = (x[x.study.isin(ok[ok].index)], True)

x = d[d.body_site.isin(SITES)].assign(y=lambda z: z.body_site)
x = cap(one_per_subject(x), ["study", "y"], CAP_SITE)  # one site per subject: avoids pairing leakage
x = cap(x, ["y"], 3000)
tasks["site"] = (x, True)

x = d[d.host_sex.isin(["female", "male"]) & (d.status != "case")]
x = x[pd.to_numeric(x.age_years, errors="coerce").fillna(30) >= 18].assign(y=lambda z: z.host_sex)
x = cap(one_per_subject(x), ["study", "y"], CAP_SEX)
ok = x.groupby("study").y.nunique() == 2
tasks["sex"] = (x[x.study.isin(ok[ok].index)], True)

x = d.assign(age=pd.to_numeric(d.age_years, errors="coerce"))
x = x[x.age.between(0, 100) & (x.status != "case")].assign(y=lambda z: z.age)
x = cap(one_per_subject(x), ["study"], CAP_AGE)
tasks["age"] = (x, False)

for t, (x, cls) in tasks.items():
    assert not x.run.isin(SEEN).any(), t
    nst = x.study.nunique()
    if cls:
        vc = x.y.value_counts(); per_cls_st = x.groupby("y").study.nunique()
        desc = "; ".join(f"{k}:{vc[k]}({per_cls_st[k]}st)" for k in vc.index)
        # classes failing the rule are dropped; the task needs >=2 remaining classes and >=3 studies
        good = [k for k in vc.index if vc[k] >= MIN_CLS and per_cls_st[k] >= 3]
        if len(good) < len(vc): desc += " | dropped " + ",".join(str(k) for k in vc.index if k not in good)
        x = x[x.y.isin(good)]; nst = x.study.nunique()
        keep = len(good) >= 2 and nst >= 3
    else:
        keep = nst >= 3 and len(x) >= MIN_REG
        desc = f"age mean {x.y.mean():.1f} sd {x.y.std():.1f}"
    rows.append(dict(task=t, n=len(x), studies=nst, classes=desc, included=keep))
    if keep:
        x = add_folds(x, cls)
        cols = (["run", "study", "split_group", "sample", "subject", "y", "fold_grp"]
                + [f"fold_grp{s}" for s in range(1, N_FOLD_SEEDS)]
                + ["fold_rand", "instrument_platform", "library_layout", "reads_mapped", "body_site"]
                + [c for c in ("pipeline",) if c in x])  # MGnify pipeline version (A4 technical probe)
        x.rename(columns={"sample_accession": "sample"})[cols].to_csv(f"{OUT}/{t}.tsv", sep="\t", index=False)
s = pd.DataFrame(rows); s.to_csv(f"{OUT}/summary.tsv", sep="\t", index=False)
print(s.to_string())
if not s.included.any():
    sys.exit("no task passes the inclusion rule; check the MGnify download (mg_fetch_tax.log)")
allr = pd.concat([pd.read_csv(f"{OUT}/{t}.tsv", sep="\t", usecols=["run"]) for t in s[s.included].task])
allr.drop_duplicates().to_csv(f"{OUT}/all_runs.txt", index=False, header=False)
print("unique runs", allr.run.nunique())

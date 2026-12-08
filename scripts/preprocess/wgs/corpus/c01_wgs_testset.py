"""WGS (shotgun) 16S→WGS transfer test set. WGS never enters pretraining (decided 11-10).

Input:  data/preprocess/wgs16s/tables_wgs_985/ (w01 output after the 98.5/94.5 reclass, w02), the vocab of the model's corpus
        (--vocab-from, default 16S_subj_v1 = corpus of the selected model), data/preprocess/metadata/run_metadata.tsv,
        data/preprocess/metadata/sample_metadata.tsv, data/preprocess/bench/run_meta_joined.parquet (16S runs, for pairing)
Output: data/preprocess/corpus/<--out-corpus>/  vocab.tsv + resolvable.tsv (copied), runs.tsv, tokens.npz, build.json
          Same format as s16/corpus/c01_build_corpus.py, so c03_embed.py --corpus can embed it with the selected model unchanged.
          Every run is split=test. The selected model has no [WGS] / [REG:WGS] token, so WGS runs are encoded
          as [16S] [REG:other] [PLT:x] [MODE:unknown] [DEPTH:x]; runs.tsv column `source` = WGS (not `modality`,
          which data.py would map to the missing [WGS] token).
          Taxa outside the vocab: an HMT folds into its "Genus (unresolved)" token, else the taxon is dropped.
        data/preprocess/bench_wgs/run_meta_joined.parquet  same columns as ours_tables/explore_labels.py (keep, depth>=1000),
          input of BENCH_DIR=bench/wgs build_tasks.py
        data/preprocess/bench_wgs/pairs_16s.tsv  WGS run <-> 16S run of the same sample (both QC-pass), with the 16S run's
          split in the vocab corpus (train = the 16S side was pretrained on)
        data/preprocess/bench_wgs/feat/  written by --feat after build_tasks: runs.txt, {species,genus}_counts.npz, *_names.txt

usage (env fm-bench, on LAN):
  python c01_wgs_testset.py
  BENCH_DIR=~/OralMicro-FM/bench/wgs python ../../paper/bench/build_tasks.py   (from scripts/preprocess/corpus)
  python c01_wgs_testset.py --feat
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path.home() / "OralMicro-FM"
EHOMD_INFO = ROOT / "data/external/ehomd/ehomd_V16.03.info.tsv"  # as s16/corpus/c01
MIN_DEPTH, MIN_TOK = 1000, 2  # same QC as s16/corpus/c01


def log(*a):
    print("[c01_wgs]", *a, flush=True)


def build(a):
    T, VC = ROOT / a.tables, ROOT / "data/preprocess/corpus" / a.vocab_from
    out = ROOT / "data/preprocess/corpus" / a.out_corpus; out.mkdir(parents=True, exist_ok=True)
    B = ROOT / "data/preprocess/bench_wgs"; B.mkdir(parents=True, exist_ok=True)
    vocab = pd.read_csv(VC / "vocab.tsv", sep="\t", keep_default_na=False)
    V = len(vocab)
    tid = dict(zip(vocab.token, vocab.id))
    gname = {n: i for n, i, k in zip(vocab.name, vocab.id, vocab.kind) if k == "genus"}  # "Genus (unresolved)"

    s = pd.read_csv(T / "species_counts.tsv.gz", sep="\t", dtype={"hmt": str}, keep_default_na=False)
    log(f"{len(s):,} rows, {s.run.nunique():,} runs, {s['count'].sum():,} reads")
    ehomd = pd.read_csv(EHOMD_INFO, sep="\t", usecols=["hmt", "genus"]).drop_duplicates("hmt")
    hmt_genus = dict(zip(ehomd.hmt, ehomd.genus))
    res = s.hmt != ""
    tok = np.full(len(s), -1, np.int64)
    tok[res] = s.hmt[res].map(tid).fillna(-1).to_numpy()
    tok[~res] = s.species[~res].map(gname).fillna(-1).to_numpy()
    # HMTs outside the vocab -> their genus' unresolved token (same rule as a 16S species outside its region)
    fold = res.to_numpy() & (tok < 0)
    g = s.hmt[fold].map(hmt_genus)
    g = g.where(g.notna(), s.species[fold].str.split().str[0]).astype(str).str.replace("_", " ")
    tok[fold] = (g + " (unresolved)").map(gname).fillna(-1).to_numpy()
    drop = tok < 0
    st = {"rows": len(s), "reads": int(s["count"].sum()),
          "hmt_folded_reads": int(s["count"][fold & ~drop].sum()), "hmt_folded_taxa": int(s.hmt[fold & ~drop].nunique()),
          "dropped_reads": int(s["count"][drop].sum()), "dropped_taxa": sorted(s.species[drop].unique().tolist())}
    log(f"outside vocab: {st['hmt_folded_taxa']} HMTs folded to genus ({st['hmt_folded_reads']:,} reads), "
        f"{len(st['dropped_taxa'])} taxa dropped ({st['dropped_reads']:,} reads)")

    # one row per (run, token), runs sorted by name, tokens by count desc (ties by id), as s16/corpus/c01
    run_names = np.array(sorted(s.run.unique()), dtype=object)
    rix = {r: i for i, r in enumerate(run_names)}
    rc = s.run.map(rix).to_numpy().astype(np.int64)
    rc, tk, ct = rc[~drop], tok[~drop], s["count"].to_numpy()[~drop]
    uk, inv = np.unique(rc * V + tk, return_inverse=True)
    ct = np.bincount(inv, weights=ct).astype(np.int64)
    rc, tk = uk // V, (uk % V).astype(np.int32)
    o = np.lexsort((tk, -ct, rc))
    rc, tk, ct = rc[o], tk[o], ct[o].astype(np.int32)
    nrun = len(run_names)
    n_tok = np.bincount(rc, minlength=nrun)
    offsets = np.concatenate([[0], np.cumsum(n_tok)]).astype(np.int64)

    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str,
                     usecols=["run_accession", "sample_accession", "keep", "multi_sample_run",
                              "instrument_platform", "library_layout", "region_inferred"])
    rmi = rm.set_index("run_accession")
    study = s.drop_duplicates("run").set_index("run").study
    plats = {t[5:-1] for t in vocab.token if t.startswith("[PLT:")}
    runs = pd.DataFrame({"run": run_names, "study": study.reindex(run_names).to_numpy(), "row": np.arange(nrun),
                         "depth": np.bincount(rc, weights=ct, minlength=nrun).astype(np.int64), "n_tok": n_tok})
    plat = runs.run.map(rmi.instrument_platform).fillna("OTHER")
    runs["region"], runs["region_src"] = "other", "wgs"
    runs["platform"] = plat.where(plat.isin(plats), "OTHER")
    runs["mode"], runs["split"] = "unknown", "test"
    runs["qc"] = ((runs.depth >= MIN_DEPTH) & (runs.n_tok >= MIN_TOK)).astype(int)
    runs["source"] = "WGS"
    for f in ("vocab.tsv", "resolvable.tsv"):
        shutil.copy(VC / f, out / f)
    np.savez(out / "tokens.npz", offsets=offsets, tok=tk, cnt=ct)
    runs.to_csv(out / "runs.tsv", sep="\t", index=False)
    st.update(n_runs=nrun, qc_pass=int(runs.qc.sum()), studies=int(runs.study.nunique()),
              qc_studies=int(runs.study[runs.qc == 1].nunique()), platform=runs.platform.value_counts().to_dict(),
              vocab_from=str(VC), tables=str(T), tables_md5=open(T / "MD5SUMS").read().split("\n"))
    json.dump(st, open(out / "build.json", "w"), indent=1, default=int)
    log(f"corpus -> {out}: {nrun:,} runs, qc {st['qc_pass']:,} ({st['qc_studies']} studies)")

    # labels: the explore_labels.py join, depth = reads mapped to the vocab
    sm = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, keep_default_na=False)
    d = runs[["run", "study"]].assign(reads_mapped=runs.depth)
    d = d.merge(rm, left_on="run", right_on="run_accession", how="left").merge(
        sm, on="sample_accession", how="left", suffixes=("", "_s"))
    n0 = len(d)
    d = d[(d.keep == "1") & (d.keep_s == "1") & (d.reads_mapped >= MIN_DEPTH)
          & d.run.isin(set(runs.run[runs.qc == 1]))]
    d.to_parquet(B / "run_meta_joined.parquet")
    log(f"run_meta_joined: {len(d):,}/{n0:,} runs ({d.study.nunique()} studies, {d.sample_accession.nunique():,} samples)")

    # 16S partner of the same sample (16S side: QC-pass bench join), with its split in the vocab corpus
    j = pd.read_parquet(ROOT / "data/preprocess/bench/run_meta_joined.parquet", columns=["run", "sample_accession"])
    c16 = pd.read_csv(VC / "runs.tsv", sep="\t", usecols=["run", "split", "qc"])
    p = d[["run", "study", "sample_accession", "reads_mapped"]].merge(
        j.rename(columns={"run": "run_16s"}), on="sample_accession")
    p = p.merge(c16.rename(columns={"run": "run_16s", "split": "split_16s", "qc": "qc_16s"}), on="run_16s", how="left")
    p = p[p.qc_16s == 1].drop(columns="qc_16s").rename(columns={"run": "run_wgs", "sample_accession": "sample"})
    p.to_csv(B / "pairs_16s.tsv", sep="\t", index=False)
    log(f"pairs: {len(p):,} pairs, {p['sample'].nunique():,} samples, {p.run_wgs.nunique():,} WGS runs; "
        f"16S side split {p.drop_duplicates('run_16s').split_16s.value_counts().to_dict()}")


def feat(a):
    """Count matrices for the WGS task runs, bench feat format (lineage tables are not built)."""
    T, B = ROOT / a.tables, ROOT / "data/preprocess/bench_wgs"
    F = B / "feat"; F.mkdir(exist_ok=True)
    runs = [l.strip() for l in open(B / "tasks/all_runs.txt") if l.strip()]
    ridx = {r: i for i, r in enumerate(runs)}
    for kind in ("genus", "species"):
        df = pd.read_csv(T / f"{kind}_counts.tsv.gz", sep="\t", dtype=str, keep_default_na=False,
                         usecols=["run", kind, "count"])
        df = df[df.run.isin(ridx)].astype({"count": np.int64}).groupby(["run", kind], as_index=False)["count"].sum()
        names = sorted(df[kind].unique()); fidx = {f: i for i, f in enumerate(names)}
        m = sp.csr_matrix((df["count"].to_numpy(), (df.run.map(ridx).to_numpy(), df[kind].map(fidx).to_numpy())),
                          shape=(len(runs), len(names)))
        sp.save_npz(F / f"{kind}_counts.npz", m)
        open(F / f"{kind}_names.txt", "w").write("\n".join(names) + "\n")
        log(f"{kind}: {m.shape}, empty runs {int((m.sum(1) == 0).sum())}")
    open(F / "runs.txt", "w").write("\n".join(runs) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="data/preprocess/wgs16s/tables_wgs_985")
    ap.add_argument("--vocab-from", default="16S_subj_v1")
    ap.add_argument("--out-corpus", default="WGS_985_test")
    ap.add_argument("--feat", action="store_true", help="after build_tasks: write data/preprocess/bench_wgs/feat")
    a = ap.parse_args()
    feat(a) if a.feat else build(a)

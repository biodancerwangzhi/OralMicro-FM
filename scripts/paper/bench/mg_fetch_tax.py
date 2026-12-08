"""Part A main benchmark input: MGnify's own SSU taxonomy for every labelled oral amplicon run. env fm-bench.

usage: BENCH_DIR=~/OralMicro-FM/bench/mgnify python mg_fetch_tax.py [candidates|fetch|join|all]
  candidates  MGnify oral amplicon analyses (m01 catalog) x ENA run/sample metadata, keep labelled runs
              -> BENCH_DIR/data/mgnify/candidates.tsv
  fetch       per MGnify study, download the SSU "Taxonomic assignments" tsv of every pipeline version,
              keep candidate runs (resumable: finished studies are listed in fetch.done)
              -> BENCH_DIR/data/mgnify/tax_long.tsv (run, pipeline, lineage, count), fetch.log
  join        newest pipeline per run, reads_mapped = its total count, keep >=1000 reads
              -> BENCH_DIR/data/run_meta_joined.parquet  (input of build_tasks.py)
Inputs: ORALFM_HOME/data/external/catalog/mgnify_oral_analyses.tsv, data/preprocess/metadata/{run,sample}_metadata.tsv
MGnify tables are used for evaluation only, never for training.
"""
import io, json, os, sys, time, urllib.error, urllib.request, pandas as pd
from benchlib import H, B, BD

API = "https://www.ebi.ac.uk/metagenomics/api/v1"
D = f"{BD}/mgnify"; os.makedirs(D, exist_ok=True)
CAND, TAX, DONE = f"{D}/candidates.tsv", f"{D}/tax_long.tsv", f"{D}/fetch.done"
MIN_READS = 1000


def candidates():
    mg = pd.read_csv(f"{H}/data/external/catalog/mgnify_oral_analyses.tsv", sep="\t", dtype=str, keep_default_na=False)
    mg = mg[mg.experiment_type == "amplicon"][["run_accession", "study_accession", "pipeline_version"]]
    mg = mg.rename(columns={"study_accession": "mgys"})
    rm = pd.read_csv(f"{H}/data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str, keep_default_na=False,
                     usecols=["run_accession", "sample_accession", "study_accession", "keep", "multi_sample_run",
                              "instrument_platform", "library_layout"])
    sm = pd.read_csv(f"{H}/data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, keep_default_na=False)
    d = mg.merge(rm, on="run_accession").merge(sm, on="sample_accession", suffixes=("", "_s"))
    d = d[(d.keep == "1") & (d.keep_s == "1")]
    labelled = (d.body_site != "") | d.host_sex.isin(["male", "female"]) | (d.age_years != "") \
        | d.status.isin(["case", "control"])
    d = d[labelled]
    d.to_csv(CAND, sep="\t", index=False)
    print("candidate runs", d.run_accession.nunique(), "MGnify studies", d.mgys.nunique(),
          "ENA studies", d.study_accession.nunique(), flush=True)


def get(url, raw=False):
    for t in range(5):
        try:
            r = urllib.request.urlopen(url, timeout=180).read()
            return r if raw else json.loads(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None  # broken MGnify download link; logged and skipped
            time.sleep(5 * (t + 1))
        except Exception:
            time.sleep(5 * (t + 1))
    raise RuntimeError(url)


def fetch():
    c = pd.read_csv(CAND, sep="\t", dtype=str)
    want = set(c.run_accession)
    studies = sorted(c.mgys.unique())
    done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
    print("studies", len(studies), "already done", len(done & set(studies)), flush=True)
    new = not os.path.exists(TAX)
    out, log = open(TAX, "a"), open(f"{D}/fetch.log", "a")
    if new:
        out.write("run\tpipeline\tlineage\tcount\n")
    for s in studies:
        if s in done:
            continue
        url, files = f"{API}/studies/{s}/downloads?page_size=100", []
        while url:
            d = get(url)
            if d is None:
                break
            for x in d["data"]:
                lab = x["attributes"]["description"]["label"]
                pv = x["relationships"]["pipeline"]["data"]["id"]
                if lab.startswith("Taxonomic assignments") and "LSU" not in lab and "ITS" not in lab \
                        and x["id"].endswith(".tsv"):
                    files.append((pv, x["id"], x["links"]["self"]))
            url = d["links"].get("next")
        rows = []  # written only when the whole study is fetched, so a crash never leaves half a study
        for pv, fid, link in files:
            raw = get(link, raw=True)
            if raw is None:
                log.write(f"{s}\t{pv}\t{fid}\t404 skipped\n"); continue
            t = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str)
            tcol = "taxonomy" if "taxonomy" in t.columns else t.columns[0]  # v2/v3: '#OTU ID' ... 'taxonomy'
            runs = [x for x in t.columns if x in want]
            if not runs:
                log.write(f"{s}\t{pv}\t{fid}\t0 runs\n"); continue
            L = t.melt(id_vars=[tcol], value_vars=runs, var_name="run", value_name="count")
            L["count"] = pd.to_numeric(L["count"], errors="coerce").fillna(0)
            L = L[L["count"] > 0].groupby(["run", tcol], as_index=False)["count"].sum()
            rows += [f"{r}\t{pv}\t{lin}\t{n:g}\n" for r, lin, n in L[["run", tcol, "count"]].itertuples(index=False)]
            log.write(f"{s}\t{pv}\t{fid}\t{len(runs)} runs\t{len(t)} taxa\n")
        out.writelines(rows); out.flush(); log.flush()
        open(DONE, "a").write(s + "\n")
        print(s, len(files), "files", len(rows), "rows", flush=True)


def join():
    t = pd.read_csv(TAX, sep="\t", dtype={"pipeline": str, "lineage": str})
    t["pv"] = t.pipeline.astype(float)
    newest = t.groupby("run").pv.max()
    t = t[t.pv.values == t.run.map(newest).values]
    reads = t.groupby("run")["count"].sum()
    c = pd.read_csv(CAND, sep="\t", dtype=str, keep_default_na=False).drop_duplicates("run_accession")
    c = c.rename(columns={"run_accession": "run", "study_accession": "study"})
    c["reads_mapped"] = c.run.map(reads)
    c["pipeline"] = c.run.map(newest).astype(str)
    print("candidates", len(c), "with MGnify taxonomy", c.reads_mapped.notna().sum(),
          f">= {MIN_READS} reads", (c.reads_mapped >= MIN_READS).sum())
    c = c[c.reads_mapped >= MIN_READS]
    print("pipeline versions", c.pipeline.value_counts().to_dict(), "studies", c.study.nunique())
    c.to_parquet(f"{BD}/run_meta_joined.parquet")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in (("candidates", candidates), ("fetch", fetch), ("join", join)):
        if step in (name, "all"):
            f()

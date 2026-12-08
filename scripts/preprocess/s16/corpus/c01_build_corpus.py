"""Build the pretraining corpus from our ENA 16S species table (CPU only, env fm-waypoint).

Inputs (defaults on oralfm-lan):
  TABLES/species_counts.tsv.gz   run, study, hmt, species, count  (hmt empty = "Genus (unresolved)")
  STATE (state.sqlite)           read mode per run (merged / R1_only / single)
  data/preprocess/metadata/run_metadata.tsv instrument_platform
  data/preprocess/metadata/region_inferred.tsv + study_region.tsv  amplicon region (run level, study fallback)
  bench task files               runs used by downstream tasks -> split=heldout (never pretrained on);
                                 --heldout studies holds out their whole studies (site alone covers 710 studies)
  --wgs-tables DIR (optional)    w01_merge_wgs16s.py output (same species_counts format). These runs get the
                                 [WGS] modality token instead of [16S] and region "WGS" (reads from the whole gene)
  data/preprocess/metadata/sample_metadata.tsv  subject_id, for --heldout-expand subject

Outputs (OUT, default data/preprocess/corpus/16S_v1):
  vocab.tsv        id, token, kind, genus_id, n_runs, n_reads   (kind: special/tech/genus/species)
  tokens.npz       offsets[int64], tok[int32], cnt[int32]; each run sorted by count, descending
  runs.tsv         run, study, row, depth, n_tok, region, region_src, platform, mode, split, qc
                   (+ modality 16S / WGS when --wgs-tables is given)
  resolvable.tsv   region, token, n_studies   (species seen resolved in >= --min-studies studies of that region)
  build.json       arguments and counts

usage: python c01_build_corpus.py [--out data/preprocess/corpus/16S_v1] [--val-frac 0.03] [--min-depth 1000]
       python c01_build_corpus.py --out data/preprocess/corpus/16S_wgs_v1 --wgs-tables data/preprocess/wgs16s/tables_wgs_v1 --heldout-expand subject
Without --wgs-tables and --heldout-expand the output is the same as before (16S_v1).
"""
import argparse, glob, json, os, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
TABLES = os.environ.get("ORALFM_TABLES", str(ROOT / "data/preprocess/tables_16s"))
STATE = os.environ.get("ORALFM_STATE", str(ROOT / "data/preprocess/tables_16s/state.sqlite"))
META = ROOT / "data/preprocess/metadata"
EHOMD_INFO = ROOT / "data/external/ehomd/ehomd_V16.03.info.tsv"
BENCH_TASK_GLOBS = [str(ROOT / "data/preprocess/bench/tasks/*.tsv"), str(ROOT / "data/preprocess/bench_mgnify/tasks/*.tsv")]

SPECIALS = ["[PAD]", "[MASK]", "[CLS]", "[16S]"]
DEPTH_EDGES = [1000, 3000, 10000, 30000, 100000]          # 6 depth bins
DEPTH_NAMES = ["<1k", "1k-3k", "3k-10k", "10k-30k", "30k-100k", ">=100k"]
MODES = ["merged", "R1_only", "single", "unknown"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def depth_bin(d):
    return np.searchsorted(DEPTH_EDGES, d, side="right")


def load_regions():
    reg = {}
    f = META / "study_region.tsv"
    study_reg = {}
    if f.exists():
        s = pd.read_csv(f, sep="\t", usecols=["study_accession", "region_main"])
        study_reg = dict(zip(s.study_accession, s.region_main))
    f = META / "region_inferred.tsv"
    if f.exists():
        r = pd.read_csv(f, sep="\t", usecols=["run_accession", "region"])
        r = r[r.region.notna() & (r.region.astype(str).str.len() > 0)]
        reg = dict(zip(r.run_accession, r.region.astype(str)))
    return reg, study_reg


def load_modes():
    out = {}
    if not os.path.exists(STATE):
        log("state.sqlite not found; mode = unknown"); return out
    con = sqlite3.connect(f"file:{STATE}?mode=ro", uri=True)
    for run, stats in con.execute("SELECT run, stats FROM runs WHERE type='16S' AND status='done'"):
        try:
            out[run] = json.loads(stats or "{}").get("mode") or "single"
        except ValueError:
            pass
    con.close()
    return out


def heldout_sets(globs):
    """runs and studies that appear in bench task files"""
    st, rn = set(), set()
    for g in globs:
        for f in glob.glob(g):
            try:
                h = pd.read_csv(f, sep="\t", nrows=0).columns
                if "study" in h and "run" in h:
                    t = pd.read_csv(f, sep="\t", usecols=["run", "study"]).astype(str)
                    st |= set(t.study); rn |= set(t.run)
            except Exception:
                pass
    return rn, st


def subject_keys(run_names):
    """run -> study|subject_id when the sample has a subject, else the sample accession (one key per person/sample)"""
    rm = pd.read_csv(META / "run_metadata.tsv", sep="\t", usecols=["run_accession", "sample_accession"])
    sm = pd.read_csv(META / "sample_metadata.tsv", sep="\t", usecols=["sample_accession", "study_accession", "subject_id"],
                     dtype=str, keep_default_na=False).drop_duplicates("sample_accession")
    sm["key"] = np.where(sm.subject_id != "", sm.study_accession + "|" + sm.subject_id, sm.sample_accession)
    smp = pd.Series(run_names).map(dict(zip(rm.run_accession, rm.sample_accession)))
    key = smp.map(dict(zip(sm.sample_accession, sm.key)))
    return key.fillna(smp).fillna(pd.Series(run_names)).to_numpy()


def pick_val(st_n, target, rng):
    val, tot = [], 0
    for s in rng.permutation(st_n.index.to_numpy()):
        if tot >= target:
            break
        if st_n[s] <= target / 4:          # many medium studies rather than one big one
            val.append(s); tot += st_n[s]
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/preprocess/corpus/16S_v1"))
    ap.add_argument("--val-frac", type=float, default=0.03, help="share of runs (by whole studies) for validation")
    ap.add_argument("--min-depth", type=int, default=1000, help="qc: minimum mapped reads")
    ap.add_argument("--min-tok", type=int, default=2, help="qc: minimum number of taxa")
    ap.add_argument("--min-runs", type=int, default=500, help="rarer regions / platforms are merged into 'other'")
    ap.add_argument("--min-studies", type=int, default=3, help="resolvable.tsv: species resolved in >= this many studies")
    ap.add_argument("--heldout", default="runs", choices=["runs", "studies", "none"],
                    help="hold out bench task runs only (default), their whole studies, or nothing")
    ap.add_argument("--heldout-expand", default="none", choices=["none", "subject"],
                    help="subject: also hold out every run of the same subject (or sample) as a heldout run, "
                         "so no other timepoint / site / modality of a bench subject is pretrained on")
    ap.add_argument("--wgs-tables", default="", help="add WGS16S runs from this w01 table dir")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    log("reading species table")
    df = pd.read_csv(f"{TABLES}/species_counts.tsv.gz", sep="\t", dtype={
        "run": "category", "study": "category", "hmt": "category", "species": "category", "count": "int32"})
    log(f"{len(df):,} rows, {df.run.cat.categories.size:,} runs")
    wgs_runs = set()
    if a.wgs_tables:
        w = pd.read_csv(f"{a.wgs_tables}/species_counts.tsv.gz", sep="\t", dtype={"hmt": str}, keep_default_na=False)
        w.loc[w.hmt == "", "hmt"] = np.nan
        wgs_runs = set(w.run)
        both = wgs_runs & set(df.run.cat.categories)
        assert not both, f"{len(both)} runs are in both tables"
        df = pd.concat([df.astype({c: str for c in ("run", "study", "hmt", "species")}).replace({"hmt": {"nan": np.nan}}),
                        w], ignore_index=True)
        df = df.astype({"run": "category", "study": "category", "hmt": "category", "species": "category",
                        "count": "int32"})
        log(f"+ WGS: {len(w):,} rows, {len(wgs_runs):,} runs -> {df.run.cat.categories.size:,} runs")
        del w
    run_names = np.asarray(df.run.cat.categories, dtype=object)
    study_names = np.asarray(df.study.cat.categories, dtype=object)
    hmt_names = np.asarray(df.hmt.cat.categories, dtype=object)
    sp_names = np.asarray(df.species.cat.categories, dtype=object)
    rc = df.run.cat.codes.to_numpy().astype(np.int64)
    sc_study = df.study.cat.codes.to_numpy()
    hc = df.hmt.cat.codes.to_numpy().astype(np.int64)
    sc = df.species.cat.codes.to_numpy().astype(np.int64)
    cnt = df["count"].to_numpy()
    del df
    nrun = len(run_names)
    run_study = np.empty(nrun, np.int64); run_study[rc] = sc_study
    del sc_study

    # species name and genus for each HMT
    res = hc >= 0
    u, first = np.unique(hc[res], return_index=True)
    hmt_sp = dict(zip(hmt_names[u], sp_names[sc[res][first]]))
    hmt_genus = {}
    if EHOMD_INFO.exists():
        info = pd.read_csv(EHOMD_INFO, sep="\t", usecols=["hmt", "genus"]).drop_duplicates("hmt")
        hmt_genus = dict(zip(info.hmt, info.genus))
    genus_of = {h: str(hmt_genus.get(h) or str(s).split()[0]).replace("_", " ") for h, s in hmt_sp.items()}
    un_genus = {c: str(sp_names[c]).replace("(unresolved)", "").strip() for c in np.unique(sc[~res])}
    genera = sorted(set(un_genus.values()) | set(genus_of.values()))

    # run-level technical fields
    log("run metadata: region / platform / mode")
    runs = pd.DataFrame({"run": run_names, "study": study_names[run_study]})
    reg, study_reg = load_regions()
    r_run = runs.run.map(reg)
    r_st = runs.study.map(study_reg)
    runs["region_src"] = np.where(r_run.notna(), "run", np.where(r_st.notna(), "study", "none"))
    runs["region"] = r_run.fillna(r_st).fillna("unknown").astype(str)
    is_wgs = runs.run.isin(wgs_runs).to_numpy()
    runs.loc[is_wgs, "region"] = "WGS"
    runs.loc[is_wgs, "region_src"] = "wgs"
    vc = runs.region.value_counts()
    runs.loc[runs.region.map(vc) < a.min_runs, "region"] = "other"
    md = pd.read_csv(META / "run_metadata.tsv", sep="\t", usecols=["run_accession", "instrument_platform"])
    runs["platform"] = runs.run.map(dict(zip(md.run_accession, md.instrument_platform))).fillna("unknown").astype(str)
    vc = runs.platform.value_counts()
    runs.loc[runs.platform.map(vc) < a.min_runs, "platform"] = "OTHER"
    modes = load_modes()
    runs["mode"] = runs.run.map(modes).fillna("unknown")
    runs.loc[~runs["mode"].isin(MODES), "mode"] = "unknown"
    regions, platforms = sorted(runs.region.unique()), sorted(runs.platform.unique())

    # vocabulary: specials, tech tokens, genus|unresolved, species (HMT)
    tech = ([f"[REG:{r}]" for r in regions] + [f"[PLT:{p}]" for p in platforms]
            + [f"[MODE:{m}]" for m in MODES] + [f"[DEPTH:{d}]" for d in DEPTH_NAMES])
    specials = SPECIALS + (["[WGS]"] if wgs_runs else [])
    rows = [(t, t, "special", -1) for t in specials] + [(t, t, "tech", -1) for t in tech]
    g0 = len(rows)
    gid = {g: g0 + i for i, g in enumerate(genera)}
    rows += [(f"{g}|unresolved", f"{g} (unresolved)", "genus", gid[g]) for g in genera]
    hmts = sorted(hmt_sp, key=lambda h: (genus_of[h], str(hmt_sp[h]), h))
    hid = {h: len(rows) + i for i, h in enumerate(hmts)}
    rows += [(h, hmt_sp[h], "species", gid[genus_of[h]]) for h in hmts]
    vocab = pd.DataFrame(rows, columns=["token", "name", "kind", "genus_id"])
    vocab.insert(0, "id", np.arange(len(vocab)))
    V = len(vocab)

    # per-row token id, merge duplicates, sort each run by count (ties by token id)
    tid_hmt = np.array([hid.get(h, -1) for h in hmt_names] + [-1], np.int64)
    tid_sp = np.full(len(sp_names), -1, np.int64)
    for c, g in un_genus.items():
        tid_sp[c] = gid[g]
    tok = np.where(res, tid_hmt[hc], tid_sp[sc])
    assert (tok >= 0).all()
    del hc, sc, res
    key = rc * V + tok
    uk, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv, weights=cnt).astype(np.int64)
    del key, inv
    rc, tok = uk // V, (uk % V).astype(np.int32)
    o = np.lexsort((-cnt, rc))
    rc, tok, cnt = rc[o], tok[o], cnt[o].astype(np.int32)
    del o, uk
    n_tok = np.bincount(rc, minlength=nrun)
    offsets = np.concatenate([[0], np.cumsum(n_tok)]).astype(np.int64)
    runs["row"] = np.arange(nrun)
    runs["depth"] = np.bincount(rc, weights=cnt, minlength=nrun).astype(np.int64)
    runs["n_tok"] = n_tok
    vocab["n_runs"] = np.bincount(tok, minlength=V)
    vocab["n_reads"] = np.bincount(tok, weights=cnt, minlength=V).astype(np.int64)

    # split by whole studies
    h_runs, h_st = heldout_sets(BENCH_TASK_GLOBS)
    held = {"runs": runs.run.isin(h_runs), "studies": runs.study.isin(h_st),
            "none": pd.Series(False, index=runs.index)}[a.heldout]
    n_held0 = int(held.sum())
    if a.heldout_expand == "subject":
        key = subject_keys(runs.run.to_numpy())
        held = held | pd.Series(key).isin(set(key[held.to_numpy()])).to_numpy()
        log(f"heldout {n_held0:,} -> {int(held.sum()):,} runs after subject expansion")
    runs["split"] = np.where(held, "heldout", "train")
    # validation studies: the 16S part is drawn exactly as before (same rng, same 16S-only counts), so a
    # 16S-only build and a 16S+WGS build share their 16S val studies; WGS val studies are drawn after, from
    # WGS-only studies (studies with both modalities stay train / heldout)
    rng = np.random.default_rng(a.seed)
    tr16 = (runs.split == "train") & ~is_wgs
    val = pick_val(runs[tr16].study.value_counts(), a.val_frac * tr16.sum(), rng)
    is_val = runs.study.isin(set(val)) & tr16
    if wgs_runs:
        st16 = set(runs.study[~is_wgs])
        trw = (runs.split == "train") & is_wgs & ~runs.study.isin(st16)
        valw = pick_val(runs[trw].study.value_counts(), a.val_frac * ((runs.split == "train") & is_wgs).sum(), rng)
        is_val |= runs.study.isin(set(valw)) & trw
    runs.loc[is_val, "split"] = "val"
    runs["qc"] = ((runs.depth >= a.min_depth) & (runs.n_tok >= a.min_tok)).astype(int)

    # empirical resolvable species per region (train runs only)
    reg_idx = {r: i for i, r in enumerate(regions)}
    run_reg = runs.region.map(reg_idx).to_numpy().astype(np.int64)
    ok_run = ((runs.split == "train") & (runs.qc == 1) & ~runs.region.isin(["unknown", "other"])).to_numpy()
    is_sp = (vocab.kind == "species").to_numpy()
    m = is_sp[tok] & ok_run[rc]
    ns = len(study_names)
    k = (run_reg[rc[m]] * V + tok[m]) * ns + run_study[rc[m]]
    pair = np.unique(k) // ns
    up, n = np.unique(pair, return_counts=True)
    keep = n >= a.min_studies
    rv = pd.DataFrame({"region": np.array(regions, dtype=object)[up[keep] // V],
                       "token": vocab.token.to_numpy()[up[keep] % V], "n_studies": n[keep]})

    log("writing")
    vocab.to_csv(out / "vocab.tsv", sep="\t", index=False)
    np.savez(out / "tokens.npz", offsets=offsets, tok=tok, cnt=cnt)
    cols = ["run", "study", "row", "depth", "n_tok", "region", "region_src", "platform", "mode", "split", "qc"]
    if wgs_runs:
        runs["modality"] = np.where(is_wgs, "WGS", "16S")
        cols.append("modality")
    runs[cols].to_csv(out / "runs.tsv", sep="\t", index=False)
    rv.to_csv(out / "resolvable.tsv", sep="\t", index=False)
    summ = {"args": vars(a), "n_runs": nrun, "n_tokens": int(len(tok)), "vocab": V,
            "n_genus": len(genera), "n_species": len(hmts), "heldout_runs": int(held.sum()),
            "heldout_runs_before_expand": n_held0, "wgs_runs": len(wgs_runs),
            "split": runs.split.value_counts().to_dict(), "qc_pass": int(runs.qc.sum()),
            "qc_pass_train": int(((runs.split == "train") & (runs.qc == 1)).sum()),
            "region_src": runs.region_src.value_counts().to_dict(), "regions": runs.region.value_counts().to_dict(),
            "platforms": runs.platform.value_counts().to_dict(), "modes": runs["mode"].value_counts().to_dict()}
    json.dump(summ, open(out / "build.json", "w"), indent=1, default=int)
    log(json.dumps({k: summ[k] for k in ("n_runs", "vocab", "split", "qc_pass_train", "region_src")}, default=int))


if __name__ == "__main__":
    main()

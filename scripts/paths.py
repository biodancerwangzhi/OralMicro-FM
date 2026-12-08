"""Project paths (layout in docs/data_migration_plan.md). Import with
    sys.path.insert(0, str(<scripts dir>)); from paths import ...
ORALFM_HOME overrides the project root (e.g. a Cloud Studio copy under /root)."""
import os
from pathlib import Path

ROOT = Path(os.environ["ORALFM_HOME"]).expanduser() if os.environ.get("ORALFM_HOME") \
    else next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
DATA = ROOT / "data"
EXTERNAL, PREPROCESS, ARCHIVE = DATA / "external", DATA / "preprocess", DATA / "archive"

CATALOG = EXTERNAL / "catalog"
EHOMD = EXTERNAL / "ehomd"
RAW_META = EXTERNAL / "metadata_raw"          # ENA/BioSample downloads + LLM/PMC caches (m02, m04, m05, m07, m08)
META = PREPROCESS / "metadata"                 # standardized tables (sample_metadata, run_metadata, ...)
META_QC = META / "qc"                          # summaries and review sheets
CORPUS = PREPROCESS / "corpus"
BENCH_DATA = PREPROCESS / "bench"              # tasks, feat, mgm2, dup_groups, run_meta_joined.parquet
TABLES_16S = PREPROCESS / "tables_16s"         # species/genus counts; full copy (zotu, sqlite) on LAN only
WGS16S = PREPROCESS / "wgs16s"
FUNC = PREPROCESS / "func"                     # tables/, per_run/, pairs_16s.tsv
LOCKBOX, APPS = PREPROCESS / "lockbox", PREPROCESS / "apps"

HDD = Path(os.environ.get("ORALFM_HDD", "/mnt/data/oralfm/data"))   # LAN hard disk
RAW_16S_DEREP = HDD / "raw/16s_derep"
RAW_WGS_SRA = HDD / "raw/wgs_sra"
HUMANN_DB = HDD / "external/humann"

_RAW = {"samples.tsv", "sample_attributes.tsv", "studies.tsv", "study_info.tsv", "study_pubs.tsv",
        "runs_ext.tsv", "cache", "llm_cache", "llm_label_cache", "llm_paper_cache", "pmc_cache",
        "spot_check_cache"}
_QC = {"tag_summary.tsv", "std_summary.tsv", "label_summary.tsv", "paper_label_summary.tsv",
       "build_summary.tsv", "unmapped_values.tsv", "manual_review.tsv", "spot_check.tsv",
       "spot_check_summary.tsv", "samples_missing.txt"}


def bench_data(bench_dir):
    """Input data of a benchmark dir (tasks, feat, mgm2, ...); emb/results/logs stay in bench_dir.
    .../bench -> preprocess/bench; .../bench/<name> -> preprocess/bench_<name>, else old bench_dir/data."""
    if os.environ.get("BENCH_DATA"):
        return Path(os.environ["BENCH_DATA"]).expanduser()
    b = Path(os.path.expanduser(str(bench_dir)))
    d = PREPROCESS / ("bench" if b.name == "bench" else f"bench_{b.name}")
    return d if d.is_dir() or not (b / "data").is_dir() else b / "data"


def meta_file(name, base=None):
    """Metadata file by name. base given (old flat --meta dir) -> base/name; else raw/qc/standardized split."""
    if base is not None:
        return Path(base) / name
    return (RAW_META if name in _RAW else META_QC if name in _QC else META) / name

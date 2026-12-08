"""Shared helpers (numpy/pandas only, so every env can import it).

Paths: one benchmark = one directory BENCH_DIR with data/{tasks,feat}, emb, results, logs.
  BENCH_DIR unset          -> ~/OralMicro-FM/bench          (our ENA 16S tables; now part B baseline)
  BENCH_DIR=.../bench/mgnify                                 (MGnify taxonomy tables; part A main benchmark)
ORALFM_HOME (default ~/OralMicro-FM) holds data/preprocess/metadata, data/external/catalog and models/external.
BENCH_FEAT/BENCH_EMB/BENCH_RES still override single directories (MGnify-input control).
"""
import os, numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

H = os.path.expanduser(os.environ.get("ORALFM_HOME", "~/OralMicro-FM"))
B = os.path.expanduser(os.environ.get("BENCH_DIR", f"{H}/bench"))
BD = bench_data(B)
TASKS_DIR = f"{BD}/tasks"
FEAT = os.environ.get("BENCH_FEAT", f"{BD}/feat")
EMB = os.environ.get("BENCH_EMB", f"{B}/emb")
RES = os.environ.get("BENCH_RES", f"{B}/results")
MODELS = f"{H}/models/external"
SEED = 20261029
N_FOLD_SEEDS = 5  # fold_grp (seed 0, frozen) + fold_grp1..4: extra study-grouped partitions for probe variance
DISEASE = ["perio", "caries", "gingivitis", "oscc", "ibd", "covid", "hiv"]
for _d in (EMB, RES):
    os.makedirs(_d, exist_ok=True)


def task_list():
    """Tasks that passed the inclusion rule in build_tasks.py, in summary order."""
    s = pd.read_csv(f"{TASKS_DIR}/summary.tsv", sep="\t")
    return s[s.included.astype(str) == "True"].task.tolist()


def kind_of(task):
    return "reg" if task == "age" else ("bin" if task in DISEASE or task == "sex" else "mc")


def fold_col(split):
    """grp | grp1..grp4 | rand -> column name in tasks/{task}.tsv."""
    if split == "rand":
        return "fold_rand"
    return "fold_grp" + split[3:]


def load_runs():
    return [l.strip() for l in open(f"{FEAT}/runs.txt") if l.strip()]


def load_names(kind):
    return np.array([l.rstrip("\n") for l in open(f"{FEAT}/{kind}_names.txt") if l.strip()])


def load_counts(kind, variant="base"):
    """Dense float64 matrix runs x features. variant: base | r1k | pres."""
    f = f"{FEAT}/{kind}_counts{'_r1k' if variant == 'r1k' else ''}.npz"
    z = np.load(f)
    shape = tuple(z["shape"])
    X = np.zeros(shape, dtype=np.float64)
    rows = np.repeat(np.arange(shape[0]), np.diff(z["indptr"]))
    X[rows, z["indices"]] = z["data"]
    if variant == "pres":
        X = (X > 0).astype(np.float64)
    return X


def save_emb(name, E, meta=None):
    E = np.asarray(E, dtype=np.float32)
    np.save(f"{EMB}/{name}.npy", E)
    print(f"saved {name} {E.shape} nan={int(np.isnan(E).sum())}", flush=True)
    if meta is not None:
        pd.DataFrame(meta).to_csv(f"{EMB}/{name}.meta.tsv", sep="\t", index=False)


# HOMD/GTDB-era phylum names -> legacy names used by MGM2 fallback and Waypoint vocab
PHYLUM_OLD = {
    "Actinomycetota": "Actinobacteria", "Bacillota": "Firmicutes", "Bacteroidota": "Bacteroidetes",
    "Chlamydiota": "Chlamydiae", "Chlorobiota": "Chlorobi", "Chloroflexota": "Chloroflexi",
    "Cyanobacteriota": "Cyanobacteria", "Fusobacteriota": "Fusobacteria",
    "Methanobacteriota": "Euryarchaeota", "Mycoplasmatota": "Tenericutes",
    "Patescibacteria": "Candidatus_Saccharibacteria", "Pseudomonadota": "Proteobacteria",
    "Spirochaetota": "Spirochaetes", "Synergistota": "Synergistetes",
    "Verrucomicrobiota": "Verrucomicrobia",
}

# post-2018 genus renames/splits -> name used in pre-2020 references (MGM / Waypoint vocab). "syn" variant.
GENUS_OLD = {
    "Schaalia": "Actinomyces", "Peptidiphaga": "Actinomyces", "Segatella": "Prevotella", "Hoylesella": "Prevotella",
    "Pseudoleptotrichia": "Leptotrichia", "Lancefieldella": "Atopobium", "Fannyhessea": "Atopobium",
    "Arachnia": "Propionibacterium", "Alkalihalobacillus": "Bacillus", "Stutzerimonas": "Pseudomonas",
    "Mycolicibacterium": "Mycobacterium", "Paenacidovorax": "Acidovorax",
    **{g: "Lactobacillus" for g in ("Limosilactobacillus", "Lacticaseibacillus", "Ligilactobacillus",
                                    "Lactiplantibacillus", "Lentilactobacillus", "Levilactobacillus")},
    **{g: "Mycoplasma" for g in ("Metamycoplasma", "Mycoplasmopsis", "Mycoplasmoides")},
    **{g: "Candidatus_Saccharimonas" for g in ("Nanosynbacter", "Saccharimonas", "Nanoperiomorbus",
                                               "Parvisynbacter", "Nanogingivalis", "Nanosyncoccus")},
}

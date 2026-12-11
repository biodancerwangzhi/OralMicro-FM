# OralMicro-FM

[![Data & Weights DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24944058.svg)](https://doi.org/10.5281/zenodo.24944058)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OralMicro-FM: a species-resolved foundation model of the human oral microbiome**

OralMicro-FM is a 39.78M-parameter bidirectional Transformer encoder (`d_model=512`, `12` layers, `8` attention heads) pretrained with species-only masked taxonomic modeling on **OralMicro-Corpus** (`103,742` human oral 16S rRNA amplicon profiles across `379` BioProjects, mapped to eHOMD V16.03 species-first taxonomy). Frozen representations transfer across downstream oral and systemic disease benchmarks, cross-modality shotgun metagenomic (WGS) profiles (`5,769` samples) and HUMAnN 3.9 functional pathways, longitudinal clinical trajectories, and ecological perturbation analyses without task-specific fine-tuning.

---

## Pretrained Weights & Data Deposit

All pretrained weights, processed pretraining/test corpora, benchmark tables, and figure source data are archived on Zenodo (**CC-BY-4.0**):

- **Zenodo record**: https://doi.org/10.5281/zenodo.24944058 (13 archives, ~520 MB total)
- **Archive manifest & checksums**: [`zenodo_upload/MANIFEST.tsv`](zenodo_upload/MANIFEST.tsv) and [`zenodo_upload/MD5SUMS`](zenodo_upload/MD5SUMS)

---

## Quickstart (`oralmicro-fm` Python Package)

Install the standalone inference and analysis package from `package/`:

```bash
pip install -e package/
```

Download and verify the frozen pretrained weights (`model_oralmicro_fm.tar.gz`, 141 MB) directly from Zenodo:

```bash
oralmicro-fm fetch
```

Compute 512-dimensional sample embeddings from a long-format eHOMD species count table:

```bash
oralmicro-fm embed species_counts.tsv -o emb.parquet --runs run_meta.tsv
```

### Python API

```python
import oralmicro_fm as ofm

# Load frozen model (auto-fetched & MD5-verified from Zenodo into ~/.cache/oralmicro-fm)
fm = ofm.load_pretrained()

# Compute sample embeddings (table columns: run, hmt, species, count)
E = ofm.embed(table, runs, model=fm)

# Evaluate with grouped cross-validation linear probes
res, oof = ofm.eval.probe(E.loc[task.run].to_numpy(), task, kind="bin", split="grp")
```

For full package documentation (including four-level interpretability outputs via `oralmicro_fm.analysis`: per-taxon contextual states, per-sample embeddings, masked conditional probabilities / pseudo-log-likelihood, and *in silico* perturbation responses), see [`package/README.md`](package/README.md).

---

## Repository Structure

```text
.
├── package/                  # Standalone `oralmicro-fm` Python package (CLI + API + tests)
│   ├── pyproject.toml
│   ├── src/oralmicro_fm/
│   └── tests/
├── scripts/                  # End-to-end reproduction scripts (3 modules)
│   ├── preprocess/           # Metadata curation, 16S/WGS eHOMD classification, corpus & functional tables
│   ├── model/                # Transformer pretraining, grid search, embedding extraction
│   ├── paper/                # Benchmarks, cross-modality/clinical/interpretability analyses & figure plotting
│   ├── VERSIONS.md           # Pinned software & baseline model versions
│   ├── common.sh             # Shared environment & data helper functions
│   └── paths.py              # Central path registry
├── zenodo_upload/            # Zenodo release manifest (MANIFEST.tsv, MD5SUMS, README.md)
├── LICENSE                   # MIT License (code)
└── README.md
```

---

## Reproducing the Paper

1. **Install environments** (uses `micromamba` with pinned versions in [`scripts/VERSIONS.md`](scripts/VERSIONS.md)):
   ```bash
   bash scripts/preprocess/install.sh   # env: oralstream
   bash scripts/model/install.sh        # env: oralfm
   bash scripts/paper/install.sh        # envs: fm-bench, fm-mgm, fm-mgm2, fm-waypoint
   ```
2. **Download and extract Zenodo archives** from https://doi.org/10.5281/zenodo.24944058 into the repository root (every `.tar.gz` archive preserves repository-relative paths under `data/`, `models/`, and `runs_paper/`):
   ```bash
   md5sum -c zenodo_upload/MD5SUMS
   for f in *.tar.gz; do tar -xzf "$f"; done
   ```
3. **Run modules**: see [`scripts/README.md`](scripts/README.md) and module-level READMEs (`scripts/preprocess/README.md`, `scripts/paper/README.md`, `scripts/paper/bench/README.md`) for step-by-step commands.

> **Note:** Core model scripts in `scripts/model/` (`c02_pretrain.py`, `c03_embed.py`, `data.py`, `model.py`) are MD5-checked by the paper grid definitions and should not be modified when reproducing manuscript results.

---

## License & Citation

- **Code**: Released under the [MIT License](LICENSE).
- **Pretrained weights & processed data**: Released under **CC-BY-4.0** on Zenodo (https://doi.org/10.5281/zenodo.24944058); eHOMD V16.03 reference files remain subject to [eHOMD terms](https://www.homd.org), and MGnify benchmark tables remain subject to EMBL-EBI terms.

If you use OralMicro-FM or OralMicro-Corpus in your research, please cite:

> Wang, Z. et al. *OralMicro-FM: a species-resolved foundation model of the human oral microbiome* (2026). Pretrained weights and data deposited at Zenodo: https://doi.org/10.5281/zenodo.24944058.

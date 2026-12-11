# OralMicro-FM data release (Zenodo)

Processed corpora, OralMicro-Bench task definitions, frozen OralMicro-FM weights, and figure/table source data accompanying *OralMicro-FM: a species-resolved foundation model of the human oral microbiome*.

## Layout

One Zenodo record, flat files:

```
README.md          this file
MANIFEST.tsv       package list: contents, size, which script uses it, licence
MD5SUMS            md5 of every .tar.gz (written by the pack script)
*.tar.gz           one archive per download unit
```

Every archive holds paths relative to the project root, so it is
extracted with `tar -xzf <pkg>.tar.gz -C <project_root>`.

Package name prefixes follow the three script modules:

- `preprocess_*`: inputs and outputs of `scripts/preprocess/` (metadata, eHOMD, 16S/WGS tables, functional tables)
- `model_*`: corpora and the trained model for `scripts/model/`
- `paper_*`: benchmark tasks, features and results for `scripts/paper/`

## Download from scripts

The download scripts fetch packages by name from a pinned record version
(not the concept DOI), check md5 against `scripts/VERSIONS.md`, and cache
them in `${ORALFM_CACHE:-~/.cache/oralmicro-fm}/zenodo/`.
`ORALFM_SRC` (local dir, ssh host or http mirror) still overrides Zenodo.

## Not included

- `metadata_raw/` (raw ENA/BioSample dumps; rebuilt by `scripts/preprocess/metadata/`)
- `func/per_run/` (4.1 GB per-run HUMAnN/MetaPhlAn output); only merged tables are shipped
- Raw reads (public on ENA/SRA; run accessions are in the metadata tables)
- Third-party model weights (MGM, MGM2, Waypoint, NTv3); fetched from their own sources at pinned revisions. NTv3 cannot be redistributed.

## Licences

Data produced by this project: CC-BY-4.0.
eHOMD V16.03 files: eHOMD terms of use (https://www.homd.org).
MGnify-derived taxonomy (`paper_bench_mgnify`): EMBL-EBI terms of use.

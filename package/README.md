# oralmicro-fm

Python inference and analysis package for **OralMicro-FM: a species-resolved foundation model of the human oral microbiome**.

- **Source & paper scripts**: https://github.com/biodancerwangzhi/OralMicro-FM
- **Pretrained weights & data (Zenodo)**: https://doi.org/10.5281/zenodo.24944059

## Installation

```bash
pip install oralmicro-fm
# or from a local clone of the repository:
pip install -e package/
```

## Quickstart

```bash
oralmicro-fm fetch                         # downloads & verifies weights from Zenodo (10.5281/zenodo.24944059); or pass --source models/oralmicro_fm
oralmicro-fm embed species_counts.tsv -o emb.parquet --runs run_meta.tsv
```

```python
import oralmicro_fm as ofm
fm = ofm.load_pretrained()                 # cached in $ORALFM_CACHE or ~/.cache/oralmicro-fm
E = ofm.embed(table, runs, model=fm)       # table: run, hmt, species, count (long format)
res, oof = ofm.eval.probe(E.loc[task.run].to_numpy(), task, kind="bin", split="grp")
```

## Modules

| Module | What | Source in `scripts/` |
|---|---|---|
| `model` | `OralFM` network | `model/model.py` (unchanged copy) |
| `data` | `Corpus`, `Encoder` | `model/data.py` (+ `Corpus.from_arrays`) |
| `hub` | cache, Zenodo download, md5 check | standalone |
| `pretrained` | `load_pretrained`, `tokenize`, `embed` | `model/c03_embed.py`, `paper/lib/paperlib.load` |
| `baselines` | CLR, relative abundance | `paper/bench/probe.py` `features()` |
| `eval` | linear probe with grouped folds | `paper/bench/probe.py` |
| `analysis` | four output levels: `token_states` / `static_vectors` (per taxon), `embed_corpus` (per sample), `mlm_scores` / `fill_mask` (conditional prediction, pseudo-log-likelihood), `variants` + `response` (edited samples) | standalone; masking as `paper/x_interp_knockout.py` |

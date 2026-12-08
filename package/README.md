# oralmicro-fm

Python package of OralMicro-FM. Development version (0.1.0.dev0), not on PyPI yet.

```bash
pip install -e package/                    # from the project root
oralmicro-fm fetch                         # downloads weights from Zenodo (10.5281/zenodo.24944059); or pass --source models/oralmicro_fm
oralmicro-fm embed species_counts.tsv -o emb.parquet --runs run_meta.tsv
```

```python
import oralmicro_fm as ofm
fm = ofm.load_pretrained()                 # cached in $ORALFM_CACHE or ~/.cache/oralmicro-fm
E = ofm.embed(table, runs, model=fm)       # table: run, hmt, species, count (long format)
res, oof = ofm.eval.probe(E.loc[task.run].to_numpy(), task, kind="bin", split="grp")
```

Contents:

| Module | What | Source in scripts/ |
|---|---|---|
| `model` | `OralFM` network | `model/model.py` (unchanged copy) |
| `data` | `Corpus`, `Encoder` | `model/data.py` (+ `Corpus.from_arrays`) |
| `hub` | cache, Zenodo download, md5 check | new |
| `pretrained` | `load_pretrained`, `tokenize`, `embed` | `model/c03_embed.py`, `paper/lib/paperlib.load` |
| `baselines` | CLR, relative abundance | `paper/bench/probe.py` `features()` |
| `eval` | linear probe with grouped folds | `paper/bench/probe.py` |
| `analysis` | four output levels: `token_states` / `static_vectors` (per taxon), `embed_corpus` (per sample), `mlm_scores` / `fill_mask` (conditional prediction, pseudo-log-likelihood), `variants` + `response` (edited samples) | new; masking as `paper/x_interp_knockout.py` |

The md5-locked files in `scripts/` are not touched; the package holds copies.

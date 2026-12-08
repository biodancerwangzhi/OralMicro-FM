"""Load the released model and turn species count tables into sample embeddings.

Input table (long format, same as data/preprocess/tables_16s/species_counts.tsv.gz):
    run, hmt, species, count       hmt = eHOMD id (e.g. HMT-389), empty for "Genus (unresolved)" rows
Optional run metadata: run, region (V4, V3-V4, ...), platform (ILLUMINA, ...), mode (merged, single, R1_only).
Encoding follows the training run exactly (args stored in the checkpoint; no masking, no random drop).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np, pandas as pd, torch

from .data import Corpus, Encoder
from .model import OralFM, collate
from . import hub

# Encoder options of a checkpoint and their defaults for checkpoints that predate an option.
ENC_DEFAULTS = dict(tax="hybrid", enc="rank_bin", bins="log", n_bins=16, max_len=512, region_filter=False,
                    no_tech=False, order="count", film=False, mask_sp=False, sp_first=False, bow=False,
                    bow_target="hellinger", obj="mlm", imp_r=0.33)


@dataclass
class Pretrained:
    model: OralFM
    vocab: pd.DataFrame
    resolvable: pd.DataFrame
    args: dict
    device: torch.device

    @property
    def dim(self):
        return self.args["d"]


def load_pretrained(name=hub.DEFAULT, device="auto", source=None, trained=True, seed=0):
    """trained=False keeps the architecture and encoding but uses random weights (untrained control)."""
    d = hub.model_path(name, source=source)
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    a = {**ENC_DEFAULTS, **ck["args"]}
    vocab = pd.read_csv(d / "vocab.tsv", sep="\t", keep_default_na=False)
    rv = pd.read_csv(d / "resolvable.tsv", sep="\t", keep_default_na=False)
    C = _empty_corpus(vocab, rv)
    n_bin_ids = a["n_bins"] + 2
    torch.manual_seed(seed)
    m = OralFM(len(vocab), C.to_genus, n_bin_ids, d=a["d"], layers=a["layers"], heads=a["heads"], ff=a["ff"],
               max_len=a["max_len"], drop=0.0, hier=not a.get("no_hier", False), causal=a["obj"] == "causal",
               n_study=ck.get("n_study", 0), film=a["film"], bow=a["bow"],
               imp=a["obj"] == "imp", mam=a["obj"] == "mam", g_attn=a.get("g_attn", 1.0))
    if trained:
        m.load_state_dict(ck["model"])
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    return Pretrained(m.to(dev).eval(), vocab, rv, a, dev)


def _empty_corpus(vocab, rv):
    s = pd.Series([], dtype=str)
    runs = pd.DataFrame({"run": s, "row": pd.Series([], dtype=np.int64), "depth": pd.Series([], dtype=np.int64),
                         "region": s, "platform": s, "mode": s})
    return Corpus.from_arrays(vocab, runs, np.zeros(1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int32), rv)


def tokenize(fm, table, runs=None):
    """Long count table (+ optional run metadata) -> in-memory Corpus in the model's vocabulary.

    Species rows map by hmt; "Genus (unresolved)" rows (empty hmt) map by name. An hmt missing from the
    vocabulary is folded into its genus token (first word of the species name); rows that still do not
    map are dropped and counted in the returned report. Depth = total reads of the run, as in the corpus.
    """
    V = fm.vocab
    by_tok = dict(zip(V.token, V.id))
    by_name = dict(zip(V.name[V.kind == "genus"], V.id[V.kind == "genus"]))
    t = table[["run", "hmt", "species", "count"]].copy()
    t["hmt"] = t.hmt.fillna("").astype(str)
    t["species"] = t.species.fillna("").astype(str)
    tid = t.hmt.map(by_tok)
    un = t.hmt == ""
    tid[un] = t.species[un].map(by_name)
    fold = tid.isna() & ~un
    tid[fold] = (t.species[fold].str.split().str[0] + " (unresolved)").map(by_name)
    report = {"rows": len(t), "folded_to_genus": int((fold & tid.notna()).sum()),
              "dropped_rows": int(tid.isna().sum()), "dropped_reads": int(t["count"][tid.isna()].sum())}
    t["tok"] = tid
    order = pd.unique(t.run)
    t = t[t.tok.notna()]
    g = t.groupby(["run", "tok"], sort=False)["count"].sum().reset_index()
    g["r"] = pd.Categorical(g.run, categories=order).codes
    g = g.sort_values(["r", "count"], ascending=[True, False], kind="stable")
    n = np.bincount(g.r, minlength=len(order))
    offsets = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    R = pd.DataFrame({"run": order, "row": np.arange(len(order)),
                      "depth": np.bincount(g.r, weights=g["count"], minlength=len(order)).astype(np.int64)})
    meta = runs.set_index("run") if runs is not None else pd.DataFrame(index=pd.Index([], name="run"))
    for col, prefix, fallback in (("region", "[REG:", "other"), ("platform", "[PLT:", "OTHER"),
                                  ("mode", "[MODE:", "unknown")):
        v = R.run.map(meta[col]) if col in meta else pd.Series(np.nan, index=R.index)
        # missing or unseen values -> the rare bucket, as the corpus did for values with < 500 runs
        known = v.map(lambda x: f"{prefix}{x}]" in by_tok).astype(bool)
        R[col] = np.where(known, v, fallback)
    C = Corpus.from_arrays(V, R, offsets, g.tok.to_numpy(np.int32), g["count"].to_numpy(np.int32), fm.resolvable)
    report["runs"] = len(R)
    report["runs_without_taxa"] = int((n == 0).sum())
    return C, report


def encoder(fm, C):
    a = fm.args
    return Encoder(C, tax=a["tax"], enc=a["enc"], bins=a["bins"], n_bins=a["n_bins"], max_len=a["max_len"],
                   region_filter=a["region_filter"], tech=not a["no_tech"], order=a["order"], film=a["film"],
                   mask_sp=a["mask_sp"], sp_first=a["sp_first"], bow=a["bow"], bow_target=a["bow_target"],
                   imp_r=a["imp_r"] if a["obj"] == "imp" else 0.0)


@torch.no_grad()
def embed_corpus(fm, C, rows=None, pool="mean", batch=128, amp="auto"):
    """Pooled embeddings of corpus rows (default: all). amp: 'auto' = bf16 autocast on CUDA (as in c03_embed),
    'off' = full fp32. Runs with no taxa get a zero row."""
    enc = encoder(fm, C)
    rows = np.arange(len(C.runs)) if rows is None else np.asarray(rows)
    E = np.zeros((len(rows), fm.dim), np.float32)
    n_tok = np.diff(C.offsets)[rows]
    have = np.where(n_tok > 0)[0]
    dev = fm.device
    use_amp = amp == "auto" and dev.type == "cuda"
    for s in range(0, len(have), batch):
        idx = have[s:s + batch]
        b = collate([enc.encode(int(rows[i])) for i in idx])
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            z = fm.model.pool(fm.model(b), b)[pool]
        E[idx] = z.float().cpu().numpy()
    return E


def embed(table, runs=None, model=None, pool="mean", batch=128, amp="auto", return_report=False):
    """Long species count table -> (n_runs x d) embeddings, rows in order of first appearance of each run."""
    fm = model or load_pretrained()
    C, rep = tokenize(fm, table, runs)
    E = embed_corpus(fm, C, pool=pool, batch=batch, amp=amp)
    out = pd.DataFrame(E, index=pd.Index(C.runs.run, name="run"))
    return (out, rep) if return_report else out

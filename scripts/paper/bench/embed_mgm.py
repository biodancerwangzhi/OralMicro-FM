"""MGM (general_model) embeddings. env fm-mgm.
Variants: base | r1k | pres.  Outputs emb/mgm_{variant}_{mean,last}.npy, coverage in results/coverage_mgm.tsv
"""
import sys, pickle, numpy as np, pandas as pd, torch
from transformers import GPT2LMHeadModel
from mgm.CLI.CLI_utils import find_pkg_resource
from mgm.src.utils import CustomUnpickler
from mgm.src.MicroCorpus import MicroCorpus
import os
from benchlib import load_runs, load_names, load_counts, save_emb, FEAT, RES, GENUS_OLD

runs = load_runs()
gn = load_names("genus")
lin = pd.read_csv(f"{FEAT}/genus_lineage.tsv", sep="\t", keep_default_na=False)
assert (lin.genus.values == gn).all()
tok = pd.Series(["g__" + g.replace(" ", "_") for g in gn])
# MGM's own regex g__[A-Za-z0-9_]+ would truncate placeholders / hyphenated names; exclude them
ok = (~lin.placeholder.astype(str).eq("True").values & (gn != "Unassigned")
      & tok.str.fullmatch(r"g__[A-Za-z0-9_]+").values)
with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
    tokenizer = CustomUnpickler(f).load()
phy = pd.read_csv(find_pkg_resource("resources/phylogeny.csv"), index_col=0)
invocab = ok & tok.isin(phy.index).values
print("genera usable", ok.sum(), "in MGM vocab", invocab.sum(), "missing:", list(gn[ok & ~invocab]))
model = GPT2LMHeadModel.from_pretrained(find_pkg_resource("resources/general_model")).cuda().eval()
cov = []
for variant in sys.argv[1:] or ["base", "r1k", "pres"]:
    # syn: base counts with renamed genera mapped back to their pre-2020 name
    X = load_counts("genus", "base" if variant == "syn" else variant)
    vt = pd.Series(["g__" + GENUS_OLD.get(g, g).replace(" ", "_") for g in gn]) if variant == "syn" else tok
    invocab = ok & vt.isin(phy.index).values
    tot = X.sum(1)
    cov.append(dict(variant=variant, frac_reads_in_vocab=float((X[:, invocab].sum(1) / tot).mean()),
                    frac_reads_placeholder_or_unassigned=float((X[:, ~ok].sum(1) / tot).mean()),
                    mean_genera_in_vocab=float((X[:, invocab] > 0).sum(1).mean())))
    abu = pd.DataFrame(X[:, invocab], index=runs, columns=vt[invocab].values)
    abu = abu.T.groupby(level=0).sum().T
    corpus = MicroCorpus(tokenizer=tokenizer, abu=abu, max_len=512, preprocess=True)
    idx = {r: i for i, r in enumerate(corpus.data.index)}
    T = corpus.tokens
    pad = tokenizer.pad_token_id
    Em, El = np.zeros((len(runs), 256), np.float32), np.zeros((len(runs), 256), np.float32)
    order = [idx.get(r, -1) for r in runs]
    print(variant, "runs dropped (all zero):", sum(o < 0 for o in order), flush=True)
    with torch.no_grad():
        for s in range(0, len(runs), 64):
            ii = [o for o in order[s:s + 64] if o >= 0]
            pos = [k for k, o in enumerate(order[s:s + 64]) if o >= 0]
            ids = T[ii].cuda(); am = (ids != pad).long()
            h = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            m = am.unsqueeze(-1).float()
            Em[[s + p for p in pos]] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
            last = am.sum(1) - 1
            El[[s + p for p in pos]] = h[torch.arange(len(ii)), last].cpu().numpy()
    save_emb(f"mgm_{variant}_mean", Em); save_emb(f"mgm_{variant}_last", El)
cov = pd.DataFrame(cov)
if os.path.exists(f"{RES}/coverage_mgm.tsv"):
    old = pd.read_csv(f"{RES}/coverage_mgm.tsv", sep="\t")
    cov = pd.concat([old[~old.variant.isin(cov.variant)], cov])
cov.to_csv(f"{RES}/coverage_mgm.tsv", sep="\t", index=False)
print(cov.to_string())

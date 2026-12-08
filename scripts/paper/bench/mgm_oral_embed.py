"""Embeddings for the MGM three-group experiment. env mgmenv / fm-mgm.

Same input and pooling as embed_mgm.py variant `syn` (the variant used to build the oral corpus in
mgm_oral_corpus.py); only the weights differ. Outputs emb/mgm3_{name}_{mean,last}.npy.

usage: python mgm_oral_embed.py name=model_dir [name=model_dir ...]     (model_dir "general" = published weights)
"""
import sys, numpy as np, pandas as pd, torch
from transformers import GPT2LMHeadModel
from mgm.CLI.CLI_utils import find_pkg_resource
from mgm.src.utils import CustomUnpickler
from mgm.src.MicroCorpus import MicroCorpus
from benchlib import load_runs, load_names, load_counts, save_emb, FEAT, GENUS_OLD

runs = load_runs()
gn = load_names("genus")
lin = pd.read_csv(f"{FEAT}/genus_lineage.tsv", sep="\t", keep_default_na=False)
assert (lin.genus.values == gn).all()
vt = pd.Series(["g__" + GENUS_OLD.get(g, g).replace(" ", "_") for g in gn])
ok = (~lin.placeholder.astype(str).eq("True").values & (gn != "Unassigned")
      & pd.Series(["g__" + g.replace(" ", "_") for g in gn]).str.fullmatch(r"g__[A-Za-z0-9_]+").values)
with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
    tokenizer = CustomUnpickler(f).load()
phy = pd.read_csv(find_pkg_resource("resources/phylogeny.csv"), index_col=0)
invocab = ok & vt.isin(phy.index).values
X = load_counts("genus", "base")
abu = pd.DataFrame(X[:, invocab], index=runs, columns=vt[invocab].values)
abu = abu.T.groupby(level=0).sum().T
pad = tokenizer.pad_token_id
# MicroCorpus expands to all MGM genera in float64; build in chunks (per-run preprocessing, same tokens)
parts, index = [], []
for s in range(0, len(abu), 4000):
    c = MicroCorpus(tokenizer=tokenizer, abu=abu.iloc[s:s + 4000].copy(), max_len=512, preprocess=True)
    parts.append(c.tokens); index += list(c.data.index)
T = torch.cat(parts)
T = T[:, :int((T != pad).sum(1).max())]                     # drop all-padding columns
idx = {r: i for i, r in enumerate(index)}
order = [idx.get(r, -1) for r in runs]
print("genera in MGM vocab", int(invocab.sum()), "runs dropped (all zero):", sum(o < 0 for o in order), flush=True)

for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    model = GPT2LMHeadModel.from_pretrained(find_pkg_resource("resources/general_model") if path == "general" else path)
    model = model.cuda().eval()
    Em, El = np.zeros((len(runs), 256), np.float32), np.zeros((len(runs), 256), np.float32)
    with torch.no_grad():
        for s in range(0, len(runs), 64):
            ii = [o for o in order[s:s + 64] if o >= 0]
            pos = [k for k, o in enumerate(order[s:s + 64]) if o >= 0]
            ids = T[ii].cuda(); am = (ids != pad).long()
            h = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            m = am.unsqueeze(-1).float()
            Em[[s + p for p in pos]] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
            El[[s + p for p in pos]] = h[torch.arange(len(ii)), am.sum(1) - 1].cpu().numpy()
    save_emb(f"mgm3_{name}_mean", Em); save_emb(f"mgm3_{name}_last", El)

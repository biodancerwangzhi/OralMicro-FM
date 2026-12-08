"""Random-init control: same architecture and encoder args as a trained run, weights never trained.
usage (env fm-waypoint, in scripts/model): python mk_randinit.py --from comb_rsd --name randinit_rsd
Writes runs/<name>/best.pt (+ args.json), so c03_embed.py --name <name> works unchanged."""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Corpus
from model import OralFM
from c02_pretrain import ROOT, get_args, make_encoder

ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="src", required=True)
ap.add_argument("--name", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--root", default="", help="runs dir holding --from and the output (default ROOT/runs)")
a = ap.parse_args()
root = Path(a.root).expanduser() if a.root else ROOT / "runs"
src = root / a.src; out = root / a.name; out.mkdir(parents=True, exist_ok=False)
# args.json is written at train start, so the source run need not be finished
src_args = json.load(open(src / "args.json")) if (src / "args.json").exists() else torch.load(src / "best.pt", map_location="cpu", weights_only=False)["args"]
args = get_args(["--name", a.name]); vars(args).update(src_args); args.name = a.name
C = Corpus(args.corpus); enc = make_encoder(C, args, train=False)
torch.manual_seed(a.seed)
m = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
           max_len=args.max_len, drop=0.0, hier=not args.no_hier, causal=args.obj == "causal", n_study=0)
torch.save({"model": m.state_dict(), "args": vars(args), "step": 0, "n_study": 0, "randinit_of": a.src}, out / "best.pt")
json.dump(vars(args) | {"randinit_of": a.src}, open(out / "args.json", "w"), indent=1, default=str)
print("wrote", out / "best.pt")

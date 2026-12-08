"""Resume the species-level MGM run after the machine shutdown (11-11 16:38). Same `mgm pretrain` code path;
only Trainer.train is wrapped to (1) check that checkpoint-7000 gives its recorded eval loss on the regenerated
validation split (so the train/val split is the same as before), (2) continue from that checkpoint."""
import sys, torch
from transformers import Trainer
ck, expected = sys.argv.pop(1), float(sys.argv.pop(1))
# transformers 4.33 loads optimizer / rng state with plain torch.load; torch >= 2.6 defaults to weights_only=True
# and rejects them. The files are the checkpoint written by this same run, so load them in full.
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
orig = Trainer.train
def train(self, *a, **k):
    self.model.load_state_dict(_load(f"{ck}/pytorch_model.bin", map_location="cpu"))
    got = self.evaluate()["eval_loss"]
    print(f"RESUME CHECK eval_loss {got:.6f} recorded {expected:.6f}", flush=True)
    assert abs(got - expected) < 1e-3, "validation split differs from the interrupted run"
    return orig(self, *a, resume_from_checkpoint=ck, **k)
Trainer.train = train
from mgm.CLI.main import main
sys.argv[0] = "mgm"
main()

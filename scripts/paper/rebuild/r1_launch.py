"""R1: 旧配置（gs_hybrid 选中格 d512_l8_h8_lr0.0005_m0.3）只换种子重训。命令的拼法和 s05_gridsearch_run.py 的 train() 一样。
usage: python r1_launch.py SEED   (prints the command)"""
import json, sys
from pathlib import Path
ROOT = Path("/root/OralMicro-FM"); CORE = ROOT / "scripts/model"
G = json.load(open(ROOT / "scripts/model/gridsearch/s05_gridsearch_grid_hybrid.json"))
seed = int(sys.argv[1])
c = {"d": 512, "layers": 8, "heads": 8, "lr": 0.0005, "mask-p": 0.3}
fl = dict(G["fixed"]) | c | {"ff": 4 * c["d"], "stop-step": 11110, "seed": seed}
cmd = ["/root/fmenv/bin/python", str(CORE / "c02_pretrain.py"), "--name", f"old_s{seed}", "--out", str(ROOT / "runs_paper/rebuild/r1")]
for k, v in fl.items():
    if k in ("corpus", "pairs"): v = str(ROOT / v)
    if v is True: cmd.append(f"--{k}")
    elif v is not False: cmd += [f"--{k}", str(v)]
print(" ".join(cmd))

"""R2: 输入表示对照。结构和其余参数同 R1（gs_hybrid 选中格），训练到一半（5,555 步）停，只换输入。
I1 种级（--tax species）；I2 混合（旧模型的输入）；I3 混合 + 丰度分档（--enc rank_bin）。
usage: python r2_launch.py I1|I2|I3 SEED   (prints the command)"""
import json, sys
from pathlib import Path
ROOT = Path("/root/OralMicro-FM"); CORE = ROOT / "scripts/model"
G = json.load(open(ROOT / "scripts/model/gridsearch/s05_gridsearch_grid_hybrid.json"))
inp, seed = sys.argv[1], int(sys.argv[2])
CH = {"I1": {"tax": "species"}, "I2": {}, "I3": {"enc": "rank_bin"}}[inp]
c = {"d": 512, "layers": 8, "heads": 8, "lr": 0.0005, "mask-p": 0.3}
fl = dict(G["fixed"]) | c | {"ff": 4 * c["d"], "stop-step": 5555, "seed": seed} | CH
cmd = ["/root/fmenv/bin/python", str(CORE / "c02_pretrain.py"), "--name", f"{inp.lower()}_s{seed}", "--out", str(ROOT / "runs_paper/rebuild/r2")]
for k, v in fl.items():
    if k in ("corpus", "pairs"): v = str(ROOT / v)
    if v is True: cmd.append(f"--{k}")
    elif v is not False: cmd += [f"--{k}", str(v)]
print(" ".join(cmd))

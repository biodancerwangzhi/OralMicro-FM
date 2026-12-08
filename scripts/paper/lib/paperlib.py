"""论文脚本（scripts/paper/fNN_*、sNN_*）共用的小工具：核对 md5、找到选定的模型、加载模型。

选定的模型只有一个来源：网格搜索写出的 runs_paper/gs/selected.json。
旧的 runs/ 目录一律拒绝读取。
本文件的 md5 记在用到它的 grid json 里，正式开跑后不再修改。
"""
import hashlib, json, os, sys
from pathlib import Path
import torch

LIB = Path(__file__).resolve().parent                   # scripts/paper/lib
SCRIPTS = LIB.parents[1]                                # scripts/
ROOT = SCRIPTS.parent                                   # 项目根目录
CORE = SCRIPTS / "model"                                # 模型代码（唯一一份）
for _d in (SCRIPTS / "paper/bench", CORE, LIB):         # benchlib/probe、模型代码、本目录
    sys.path.insert(0, str(_d))
from data import Corpus  # noqa: E402
from model import OralFM, collate  # noqa: E402,F401
from c02_pretrain import get_args, make_encoder, model_kw  # noqa: E402


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def check_md5(G):
    # grid json 里记了各代码文件的 md5（路径相对 scripts/），任何一个对不上就退出
    bad = [f for f, h in G["code"]["md5"].items() if md5(SCRIPTS / f) != h]
    if bad:
        sys.exit(f"code differs from the locked grid: {bad}")


def model_run(G, standin=""):
    """返回（模型目录，是否替身）。正式结果读 selected.json；--standin 只用于在选定之前试跑流程。"""
    if standin:
        run = Path(standin).expanduser().resolve()
    else:
        p = ROOT / G["model"]["source"]
        if not p.exists():
            sys.exit(f"{p} does not exist yet (grid search not finished); use --standin RUN_DIR to test the pipeline")
        run = Path(json.load(open(p))["run"])
        run = run if run.is_absolute() else ROOT / run
    if ROOT / "runs" in run.parents:
        sys.exit(f"refusing to read the old runs/ directory: {run}")
    return run, bool(standin)


def load(run, C=None, trained=True, ckpt="last", seed=0, dev="cpu"):
    """加载一个模型。trained=False 时结构和编码完全相同，但权重是随机初始化的（未训练对照）。"""
    ck = torch.load(Path(run) / f"{ckpt}.pt", map_location="cpu", weights_only=False)
    args = get_args(["--name", Path(run).name])
    vars(args).update(ck["args"])
    if not os.path.isdir(args.corpus):                  # 在别的机器上训练的：换成本机的语料目录
        args.corpus = str(ROOT / "data/preprocess/corpus" / Path(args.corpus).name)
    C = C or Corpus(args.corpus)
    enc = make_encoder(C, args, train=False)
    torch.manual_seed(seed)
    model = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
                   max_len=args.max_len, drop=0.0, hier=not args.no_hier, causal=args.obj == "causal",
                   n_study=ck.get("n_study", 0), film=args.film, bow=getattr(args, "bow", False),
                   **model_kw(args))
    if trained:
        model.load_state_dict(ck["model"])
    return model.to(dev).eval(), enc, args, C, ck

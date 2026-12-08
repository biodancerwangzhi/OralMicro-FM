#!/usr/bin/env bash
# model 模块的数据：预训练语料 16S_subj_v1（242 MB）和最终模型 oralmicro_fm（154 MB）。
# 这两份是项目自己生成的，没有公开地址，从 ORALFM_SRC 复制（本机目录 / ssh 主机 / 网址，见 scripts/common.sh）。
# 用法:
#   ORALFM_SRC=oralfm-lan:OralMicro-FM bash scripts/model/download.sh            # 全部
#   ORALFM_SRC=... bash scripts/model/download.sh --test 2000                    # 测试：全量语料复制后只保留
#                                                                                 #   2000 个训练 run 的子集
#   ORALFM_SRC=... bash scripts/model/download.sh --no-model                     # 只要语料（自己训练）
# 测试完会用小语料在 CPU 上训练 20 步（c02 --smoke），并用最终模型给 3 个 run 算嵌入。
# 选项: --env 环境名（默认 oralfm，install.sh 建的）  --corpus 语料名（默认 16S_subj_v1）
source "$(dirname "$0")/../common.sh"
ENV=oralfm; N=0; MODEL=1; CORPUS=16S_subj_v1
while [ $# -gt 0 ]; do
  case $1 in
    --test) N=$2; shift ;;
    --env) ENV=$2; shift ;;
    --corpus) CORPUS=$2; shift ;;
    --no-model) MODEL=0 ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "未知参数 $1"; exit 1 ;;
  esac
  shift
done
PY=
for d in "$HOME/miniconda3/envs/$ENV" "$HOME/micromamba/root/envs/$ENV"; do
  [ -x "$d/bin/python" ] && { PY=$d/bin/python; break; }
done
[ -n "$PY" ] || { echo "找不到环境 $ENV，请先运行 scripts/model/install.sh"; exit 1; }
cd "$ROOT"
C=data/preprocess/corpus/$CORPUS

# 测试：ORALFM_SRC 里有现成子集（如 make_test_bundle.sh 打的包）就只取子集，否则取全量语料再切
if [ "$N" != 0 ]; then
  SUB=${C}_n$N
  if [ ! -f "$SUB/tokens.npz" ] && ! pull "$SUB" 2>/dev/null; then
    [ -f "$C/tokens.npz" ] || pull "$C"
    "$PY" "$SCRIPTS/model/corpus_subset.py" --src "$C" --n "$N" --out "$SUB"
  fi
  C=$SUB
else
  [ -f "$C/tokens.npz" ] || pull "$C"
fi
if [ "$MODEL" = 1 ]; then
  [ -f models/oralmicro_fm/best.pt ] || pull models/oralmicro_fm
  check_md5sums models/oralmicro_fm
fi
"$PY" -c "import sys; sys.path.insert(0, '$SCRIPTS/model'); from data import Corpus; c = Corpus('$C'); \
print('$C:', len(c.runs), 'runs,', c.V, 'tokens in vocab')"
[ "$N" = 0 ] && { echo "完成"; exit 0; }

# 测试 1：小模型（d64, 2 层）在小语料上训练 20 步
cd "$SCRIPTS/model"
DEV=$("$PY" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
"$PY" c02_pretrain.py --name smoke --smoke --corpus "$ROOT/$C" --out "$ROOT/runs_test" --device "$DEV" | tail -2
# 测试 2：最终模型给前 3 个 run 算 mean pooling 嵌入（与 c03_embed.py 同一套编码）
[ "$MODEL" = 1 ] && "$PY" - "$ROOT/$C" "$ROOT/models/oralmicro_fm/best.pt" "$DEV" <<'PY'
import sys, torch
from data import Corpus
from model import OralFM, collate
from c02_pretrain import get_args, make_encoder, model_kw
corpus, ckpt, dev = sys.argv[1:]
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
args = get_args(["--name", "x"]); vars(args).update(ck["args"])
C = Corpus(corpus); enc = make_encoder(C, args, train=False)
m = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
           max_len=args.max_len, drop=0.0, hier=not args.no_hier, causal=args.obj == "causal",
           n_study=ck.get("n_study", 0), film=args.film, bow=getattr(args, "bow", False), **model_kw(args))
m.load_state_dict(ck["model"]); m.to(dev).eval()
b = {k: v.to(dev) for k, v in collate([enc.encode(r) for r in range(3)]).items()}
with torch.no_grad():
    z = m.pool(m(b), b)["mean"].float()
print("最终模型嵌入:", tuple(z.shape), "runs", list(C.runs.run[:3]), "norm", [round(x, 2) for x in z.norm(dim=1).tolist()])
PY
echo "测试完成"

#!/bin/bash
# 重建任务 R0：一个模型的全部评测，一条命令跑完（LAN，env fm-bench，用 GPU 出嵌入，探针用 CPU）。
# usage: bash scripts/paper/rebuild/eval_all.sh <模型目录> <名字>
#   例： bash scripts/paper/rebuild/eval_all.sh runs_paper/gs_hybrid/s2/d512_l8_h8_lr0.0005_m0.3 old
# 嵌入 tag = rb_<名字>；结果在 bench/results/rebuild/<名字>/，汇总是 result.json。
# 嵌入用 best（和 benchmark 一样），遮盖预测类的评测（E2、E3、内部指标）用 last（和图 3 b 一样）。
# 基线（种级 / 属级 CLR、未训练网络）先跑一次 baselines.sh。
set -e
RUN=$(realpath "$1"); NAME=$2; TAG=rb_$NAME
ROOT=~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python
S=$ROOT/scripts; D=$ROOT/bench/results/rebuild/$NAME
mkdir -p $D; cd $ROOT
set -x
# 1. 嵌入：16S benchmark（宏基因组一侧的嵌入在 e4_wgs.py 里算）
$PY $S/model/c03_embed.py --name $(basename $RUN) --out $(dirname $RUN) --ckpt best --tag $TAG
# 2. E5（全量标注）和 E1（1%–100% 标注，3 个种子）
(cd scripts/paper/bench && $PY probe.py --feats emb:${TAG}_mean --learner lr --splits grp --jobs 20 \
  && $PY probe.py --feats emb:${TAG}_mean --learner lr --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20)
# 3. E2、E3、E4、内部指标
$PY $S/paper/rebuild/e2_temporal.py --run $RUN --json $D/e2.json
$PY $S/paper/rebuild/e3_perturb.py --run $RUN --json $D/e3.json
$PY $S/paper/rebuild/e4_wgs.py --models $TAG=$RUN --json $D/e4.json
$PY $S/model/gridsearch/s05_gridsearch_metrics.py --run $RUN --ckpt last --json $D/internal.json
$PY $S/paper/rebuild/x_pool_readout.py --run $RUN --quick --json $D/readout_tiers.json   # 分档读回 R²（固定内部指标，11-19 加）
# 4. 汇总
$PY $S/paper/rebuild/collect.py --name $NAME --feat emb-${TAG}_mean
echo DONE_EVAL_ALL $NAME

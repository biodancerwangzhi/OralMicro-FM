#!/bin/bash
# 11-22：网格 gs_spf 第二阶段已跑完的两格，只算下游 9 任务均值（E5：嵌入 best + grp 探针），和 eval_all.sh 第 1、2 步的前一半相同。
ROOT=~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python; S=$ROOT/scripts; cd $ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for p in "d512_l12_h8_lr0.0005_m0.3 gsspf_m03" "d512_l12_h8 gsspf_m015"; do
  set -- $p; RUN=$ROOT/runs_paper/gs_spf/s2/$1; TAG=rb_$2
  $PY $S/model/c03_embed.py --name $1 --out $(dirname $RUN) --ckpt best --tag $TAG || { echo E5_FAIL $2; exit 1; }
  (cd scripts/paper/bench && $PY probe.py --feats emb:${TAG}_mean --learner lr --splits grp --jobs 14) || { echo E5_FAIL $2; exit 1; }
  echo E5_DONE $2
done
echo E5_ALL_DONE

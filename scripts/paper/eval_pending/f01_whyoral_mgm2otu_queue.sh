#!/bin/bash
# 图 1：MGM2 按论文原本的输入重跑（MicrobeAtlas 99% OTU + MGM2 发布的参考 NTv3 向量，不用自己算 NTv3）。在 LAN 上跑。
# 输入表 otu99.biom 来自 f01_whyoral_maprefotu_prep.py。120 个样本没有任何 99% OTU，MGM2 官方代码会跳过它们，收集时给全零向量。
# 可以重复启动，做完的步骤会跳过。
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
export ORALFM_HOME=~/OralMicro-FM PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
W=/mnt/data/oralfm/mgm2_otu99; T=/mnt/data/oralfm/mapref_otu/otu99.biom; P=$ORALFM_HOME/scripts/paper/eval_pending; M=$ORALFM_HOME/models/external; R=$M/MGM2_hf
NZERO=120
mkdir -p $W/logs
step() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $W/logs/queue.log; }
conda activate fm-mgm2
cd $M/MGM2
step build
[ -f $W/otu99.pkl ] || python src/data/build_dataset.py --otu_table $T --format biom \
    --ntv3_embedding $R/embeddings/reference_ntv3_embeddings.h5 --top_k_otus 768 --output $W/otu99.pkl > $W/logs/build.log 2>&1 || { step "build FAILED"; exit 1; }
for s in small medium large xlarge; do
  for st in cls mean_pool; do
    [ -f $W/out_$s-$st.h5 ] && continue
    step "extract $s $st"
    python scripts/extract_community_embeddings.py --model_dir $R/models/$s --data_file $W/otu99.pkl \
      --output $W/out_$s-$st.h5 --embedding_strategy $st --batch_size 32 --device cuda:0 --disable_progress \
      >> $W/logs/extract.log 2>&1 || step "extract $s $st FAILED"
  done
done
conda activate fm-bench
cd $ORALFM_HOME/scripts/paper/bench
step collect; python $P/f01_whyoral_mgm2seq_prep.py collect $W otu99 $NZERO > $W/logs/collect.log 2>&1 || { step "collect FAILED"; exit 1; }
F=$(for s in small medium large xlarge; do for st in cls mean_pool; do echo -n emb:mgm2_${s}_otu99_$st,; done; done)
step probe; python probe.py --feats ${F%,} --learner lr --splits grp --jobs 16 > $W/logs/probe.log 2>&1 || step "probe FAILED"
step DONE

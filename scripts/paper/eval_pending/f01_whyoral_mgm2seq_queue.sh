#!/bin/bash
# 图 1：MGM2 用原生的序列输入重跑（每个样本自己的去噪序列 → NTv3 嵌入 → MGM2 四个大小）。在 LAN 上跑。
# 序列嵌入用 MGM2 官方的 ntv3_embedding.py，一条一条算（和官方完全一致）；4 个进程同时用一块 GPU。
# 可以重复启动，做完的步骤会跳过。
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
export ORALFM_HOME=~/OralMicro-FM PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
W=/mnt/data/oralfm/mgm2_seq; P=$ORALFM_HOME/scripts/paper/eval_pending; M=$ORALFM_HOME/models/external
NT=$M/NTv3_650M_pre_local; R=$M/MGM2_hf
mkdir -p $W/logs
step() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $W/logs/queue.log; }
conda activate fm-mgm2
[ -f $W/table.biom ] && [ -f $W/need_3.fa ] || { step table; python $P/f01_whyoral_mgm2seq_prep.py table > $W/logs/table.log 2>&1 || { step "table FAILED"; exit 1; }; }
cd $M/MGM2
step "ntv3 start"
# MALLOC_MMAP_THRESHOLD_：不加的话官方脚本每条序列多占约 0.75 MB 内存不归还（分配器碎片），4 个进程 1 小时就占满 125 GB 被系统杀掉；
# 加了以后内存不涨，算出的嵌入逐位相同（2,000 条实测最大差值 0）。官方代码不改。
for k in 0 1 2 3; do
  [ -f $W/ntv3_$k.h5 ] || MALLOC_MMAP_THRESHOLD_=131072 python ntv3_embedding.py -i $W/need_$k.fa -m $NT -o $W/ntv3_$k.h5 -g 0 > $W/logs/ntv3_$k.log 2>&1 &
done
wait
for k in 0 1 2 3; do [ -f $W/ntv3_$k.h5 ] || { step "ntv3 chunk $k FAILED"; exit 1; }; done
step "ntv3 done"
[ -f $W/zotu_ntv3.h5 ] || { python $P/f01_whyoral_mgm2seq_prep.py merge > $W/logs/merge.log 2>&1 || { step "merge FAILED"; exit 1; }; }
step build
[ -f $W/seq.pkl ] || python src/data/build_dataset.py --otu_table $W/table.biom --format biom \
    --ntv3_embedding $W/zotu_ntv3.h5 --top_k_otus 768 --output $W/seq.pkl > $W/logs/build.log 2>&1 || { step "build FAILED"; exit 1; }
for s in small medium large xlarge; do
  for st in cls mean_pool; do
    [ -f $W/out_$s-$st.h5 ] && continue
    step "extract $s $st"
    python scripts/extract_community_embeddings.py --model_dir $R/models/$s --data_file $W/seq.pkl \
      --output $W/out_$s-$st.h5 --embedding_strategy $st --batch_size 32 --device cuda:0 --disable_progress \
      >> $W/logs/extract.log 2>&1 || step "extract $s $st FAILED"
  done
done
conda activate fm-bench
cd $ORALFM_HOME/scripts/paper/bench
step collect; python $P/f01_whyoral_mgm2seq_prep.py collect > $W/logs/collect.log 2>&1 || { step "collect FAILED"; exit 1; }
F=$(for s in small medium large xlarge; do for st in cls mean_pool; do echo -n emb:mgm2_${s}_seq_$st,; done; done)
step probe; python probe.py --feats ${F%,} --learner lr --splits grp --jobs 16 > $W/logs/probe.log 2>&1 || step "probe FAILED"
step DONE

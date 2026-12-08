#!/bin/bash
# Part A main benchmark on MGnify's own SSU genus tables (evaluation only), in steps.
# usage (from this folder):  bash run_mgnify_bench.sh STEP
#   data      download MGnify taxonomy -> tasks + folds -> genus features -> rarefied copy  (CPU, network)
#   embed     MGM, Waypoint 6m/45m/170m, MGM2 small..xlarge; inputs base / r1k / pres     (GPU)
#   probe     baselines + frozen-embedding probes on grp, grp1..4, rand; learning curve; tech probe (CPU)
#   finetune  8 models, split grp, one run each                                          (GPU)
#   summary   a4_extra, summarize --ci, report_tables                                     (CPU)
#   all       data -> embed -> (probe | finetune in parallel) -> summary
# Steps can be re-run: finished probe / finetune results are skipped. Notebooks: notebooks/run_notebooks.sh
# Log of the steps: $BENCH_DIR/logs/mgnify_bench.log; each script has its own log next to it.
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
# conda activate/deactivate hooks reference unset variables (e.g. ZSH_VERSION), so switch envs with -u off
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
export ORALFM_HOME=${ORALFM_HOME:-~/OralMicro-FM}
export BENCH_DIR=${BENCH_DIR:-$ORALFM_HOME/bench/mgnify}
export PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
S=$(cd "$(dirname "$0")" && pwd); L=$BENCH_DIR/logs; E=$BENCH_DIR/emb; D=$BENCH_DIR/data/mgm2
R=$ORALFM_HOME/models/external/MGM2_hf
mkdir -p $L $E $BENCH_DIR/results
cd $S
step() { echo "[$(date '+%F %T')] $*" | tee -a $L/mgnify_bench.log; }
die() { step "FAILED $*"; exit 1; }
need() { [ -e "$1" ] || die "missing $1 (run step '$2' first)"; }
cpu() { export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; }
SPLITS=grp,grp1,grp2,grp3,grp4,rand

do_data() {
  act fm-bench
  step "data: fetch MGnify taxonomy"; python mg_fetch_tax.py all >> $L/mg_fetch_tax.log 2>&1 || die mg_fetch_tax
  step "data: tasks";    python build_tasks.py       >> $L/build_tasks.log 2>&1 || die build_tasks
  step "data: tasks included: $(python -c 'from benchlib import task_list; print(",".join(task_list()))')"
  step "data: features"; python build_mgnify_feat.py >> $L/build_feat.log 2>&1 || die build_mgnify_feat
  step "data: rarefy";   python rarefy.py            >> $L/rarefy.log 2>&1 || die rarefy
  step "data done"
}

do_embed() {
  need $BENCH_DIR/data/feat/genus_counts_r1k.npz data
  step "embed: mgm";      act fm-mgm;      python embed_mgm.py base r1k pres >> $L/embed_mgm.log 2>&1 || step "mgm FAILED"
  step "embed: waypoint"; act fm-waypoint; python embed_waypoint.py base r1k pres >> $L/embed_waypoint.log 2>&1 || step "waypoint FAILED"
  step "embed: mgm2 csv"; act fm-bench;    python embed_mgm2.py csv base r1k pres >> $L/embed_mgm2.log 2>&1 || step "mgm2 csv FAILED"
  act fm-mgm2
  cd $ORALFM_HOME/models/external/MGM2
  for v in base r1k pres; do
    [ -f $D/$v.csv ] || continue
    step "embed: mgm2 build $v"
    python src/data/build_dataset.py --otu_table $D/$v.csv --format csv \
      --ntv3_embedding $R/embeddings/reference_ntv3_embeddings.h5 \
      --fallback_embedding $R/embeddings/taxonomy_fallback.h5 \
      --resolved_embedding $D/${v}_resolved.h5 --top_k_otus 768 \
      --output $D/$v.pkl >> $L/mgm2_build_$v.log 2>&1 || { step "build $v FAILED"; continue; }
    rm -f $D/$v.csv
    for s in small medium large xlarge; do
      for st in cls mean_pool; do
        python scripts/extract_community_embeddings.py --model_dir $R/models/$s \
          --data_file $D/$v.pkl --output $D/_${s}_${v}_${st}.h5 --embedding_strategy $st \
          --batch_size 64 --device cuda:0 --disable_progress >> $L/mgm2_extract.log 2>&1 \
          || step "extract $v $s $st FAILED"
      done
    done
  done
  cd $S
  step "embed: mgm2 collect"; act fm-bench; python embed_mgm2.py collect >> $L/embed_mgm2.log 2>&1 || step "collect FAILED"
  step "embed done: $(ls $E/*.npy 2>/dev/null | wc -l) embeddings"
}

do_probe() {
  need $BENCH_DIR/data/feat/genus_counts_r1k.npz data
  act fm-bench; cpu
  emb() { ls $E | grep -E "$1" | sed 's/\.npy$//; s/^/emb:/' | paste -sd,; }
  BASE=$(emb "_base_(last|mean|cls|mean_pool)\.npy$"); VAR=$(emb "_(r1k|pres)_(last|mean|cls|mean_pool)\.npy$")
  TASKS=$(python -c 'from benchlib import task_list; print(",".join(task_list()))')
  [ -n "$BASE" ] || step "probe: no embeddings yet, baselines only"
  step "probe: baselines"
  python probe.py --feats clr:genus:base --learner lr --splits $SPLITS --jobs 12 >> $L/probe.log 2>&1 || step "baseline lr FAILED"
  python probe.py --feats ra:genus:base --learner rf  --splits grp,rand --jobs 12 >> $L/probe.log 2>&1 || step "baseline rf FAILED"
  python probe.py --feats ra:genus:base --learner xgb --splits grp,rand --jobs 12 >> $L/probe.log 2>&1 || step "baseline xgb FAILED"
  [ -n "$BASE" ] || { step "probe done (baselines only)"; return; }
  step "probe: embeddings, base input"
  python probe.py --feats $BASE --splits $SPLITS --jobs 12 >> $L/probe.log 2>&1 || step "probe base FAILED"
  if [ -n "$VAR" ]; then
    step "probe: embeddings, r1k / pres input"
    python probe.py --feats $VAR --splits grp --jobs 12 >> $L/probe.log 2>&1 || step "probe variants FAILED"
  fi
  if [[ ",$TASKS," == *",site,"* ]]; then
    LC=$(echo clr:genus:base,$BASE | tr , '\n' | grep -E "^clr|mgm_base_mean|wp6m_base_last|wp45m_base_last|mgm2_(small|medium)_base_cls" | paste -sd,)
    step "probe: learning curve (site)"
    python probe.py --feats $LC --tasks site --splits grp --fracs 0.05,0.1,0.25,0.5 --seeds 3 --jobs 12 >> $L/probe.log 2>&1 || step "learning curve FAILED"
    step "probe: technical information"
    python tech_probe.py clr:genus:base,$BASE >> $L/tech_probe.log 2>&1 || step "tech_probe FAILED"
  fi
  step "probe done"
}

do_finetune() {
  need $BENCH_DIR/data/mgm2/base.pkl embed   # the MGM2 adapter reads the dataset built by the embed step
  act fm-bench
  TASKS=$(python -c 'from benchlib import task_list; print(",".join(task_list()))')
  ft() {  # env model
    step "finetune: $2 ($TASKS)"; act $1
    python finetune.py --model $2 --tasks $TASKS --split grp >> $L/ft_$2.log 2>&1 || step "finetune $2 FAILED"
  }
  ft fm-mgm mgm
  ft fm-waypoint wp6m; ft fm-waypoint wp45m; ft fm-waypoint wp170m
  for s in small medium large xlarge; do ft fm-mgm2 mgm2$s; done
  step "finetune done"
}

do_summary() {
  need $BENCH_DIR/results/probe probe
  act fm-bench; cpu
  step "summary: a4_extra";  python a4_extra.py       >> $L/summary.log 2>&1 || step "a4_extra FAILED"
  step "summary: summarize"; python summarize.py --ci >> $L/summary.log 2>&1 || step "summarize FAILED"
  step "summary: report";    python report_tables.py  >> $L/summary.log 2>&1 || step "report_tables FAILED"
  step "summary done: $BENCH_DIR/results/summary.md"
}

case "${1:-}" in
  data) do_data ;;
  embed) do_embed ;;
  probe) do_probe ;;
  finetune) do_finetune ;;
  summary) do_summary ;;
  all) do_data; do_embed; ( do_probe ) & do_finetune; wait; do_summary; step "ALL DONE" ;;
  *) sed -n 2,11p "$0"; exit 1 ;;
esac

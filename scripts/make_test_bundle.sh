#!/usr/bin/env bash
# 在有全量数据的机器（LAN）上打测试包，供连不上 LAN 的机器（Cloud Studio）上传后当 ORALFM_SRC 用。
# 用法: bash scripts/make_test_bundle.sh [N]        # N = 语料子集 run 数，默认 2000；输出 oralfm_test_bundle.tar
# 目标机器: tar -xf oralfm_test_bundle.tar -C /root/oralfm_bundle
#           ORALFM_SRC=/root/oralfm_bundle bash scripts/model/download.sh --test 2000
#           ORALFM_SRC=/root/oralfm_bundle bash scripts/paper/download.sh --test
#           ORALFM_SRC=/root/oralfm_bundle bash scripts/preprocess/metadata/download.sh refs   # eHOMD 下载失败时从包里取
# 包里没有：原始 fastq（preprocess 测试直接从 ENA 下几个样本；run 列表用包里的元数据子集）、HF 权重（目标机器从 HF 镜像下）、
#           hf_token.txt、NTv3 权重（许可禁止转发）。
source "$(dirname "$0")/common.sh"
N=${1:-2000}
cd "$ROOT"
C=data/preprocess/corpus/16S_subj_v1
PY=${PY:-$HOME/miniconda3/envs/fm-bench/bin/python}
[ -f "${C}_n$N/tokens.npz" ] || "$PY" "$SCRIPTS/model/corpus_subset.py" --src "$C" --n "$N" --out "${C}_n$N"
# 测试用元数据子集：只含 s16/build.sh、wgs/build.sh 的默认测试项目，几 KB；目标机器上 --test 不必再查 ENA
TM=data/preprocess/metadata/test; mkdir -p "$TM"
for f in data/external/catalog/oral_catalog.tsv:oral_catalog.tsv data/preprocess/metadata/run_metadata.tsv:run_metadata.tsv; do
  awk -F'\t' 'NR==1 {for (i = 1; i <= NF; i++) if ($i == "study_accession") c = i; print; next}
               $c == "PRJNA731147" || $c == "PRJDB38089"' "${f%%:*}" > "$TM/${f##*:}"
done
ITEMS=("${C}_n$N" models/oralmicro_fm "$TM"
       data/preprocess/bench/tasks data/preprocess/bench/feat data/preprocess/bench/run_meta_joined.parquet
       data/preprocess/bench/dup_groups.tsv
       data/external/ehomd/HOMD_16S_rRNA_RefSeq_V16.03.fasta data/external/ehomd/HOMD_16S_rRNA_RefSeq_V16.03.qiime.taxonomy
       data/external/ehomd/ecoli_16S_J01859.fa
       models/external/MGM2)   # MGM2 代码（paper 测试要用；GitHub 不通时从这里复制）
for p in "${ITEMS[@]}"; do [ -e "$p" ] || { echo "Missing $p" >&2; exit 1; }; done
tar -cf oralfm_test_bundle.tar --exclude hf_token.txt --exclude __pycache__ "${ITEMS[@]}"
ls -lh oralfm_test_bundle.tar

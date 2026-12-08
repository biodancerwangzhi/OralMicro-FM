#!/usr/bin/env bash
# preprocess 各 download.sh / build.sh 共用的小工具。用 source 引入，不单独运行。
# 提供:
#   pre_env 环境名                     找到环境 bin，设置 BIN 并把 $BIN 放到 PATH 最前
#   pre_refs                           下载参考库 eHOMD V16.03 + 大肠杆菌 16S J01859.1
#   meta_files                         确定元数据文件 CATALOG、RUN_META（只读，不下载、不查询 ENA）
#   test_runs 项目号 类型 最少碱基数     从元数据取测试 run：写 $OUT/catalog_类型.tsv、runs_类型.txt、run_meta.tsv
# 调用方需先设置 $OUT（测试目录）、$N（run 数，0 = 正式），可选 CATALOG、RUN_META，并已 cd 到项目根目录。

pre_env() {  # pre_env 环境名
  local name=${1:-oralstream} d base=/none
  command -v conda >/dev/null && base=$(conda info --base 2>/dev/null)
  for d in "$HOME/micromamba/root/envs/$name" "$base/envs/$name" "$HOME/miniconda3/envs/$name" \
           "$HOME/miniconda/envs/$name" "${CONDA_PREFIX:-/none}"; do
    [ -x "$d/bin/vsearch" ] && { BIN=$d/bin; export PATH=$BIN:$PATH; return 0; }
  done
  echo "Env $name not found; run scripts/preprocess/install.sh first" >&2
  return 1
}

pre_refs() {  # 参考库：eHOMD V16.03（16S 注释）和大肠杆菌 16S J01859.1（推断测序区段）
  local EH=https://www.homd.org/ftp/16S_rRNA_refseq/HOMD_16S_rRNA_RefSeq/current f fs url sum
  # 本项目用的版本按 md5 固定。设了 ORALFM_SRC 先从那里复制（homd.org 在国内约 10 KB/s 且常断），否则从网上下
  for fs in "$EH/HOMD_16S_rRNA_RefSeq_V16.03.fasta:fba155b9b99137341532c296cea57b6d" \
            "$EH/HOMD_16S_rRNA_RefSeq_V16.03.qiime.taxonomy:fc64b8e6b6f2130a0b0da8d0d6eb3df7" \
            "https://www.ebi.ac.uk/ena/browser/api/fasta/J01859.1:"; do
    url=${fs%:*}; sum=${fs##*:}
    case $url in *J01859.1) f=data/external/ehomd/ecoli_16S_J01859.fa ;; *) f=data/external/ehomd/${url##*/} ;; esac
    [ -s "$f" ] || [ -z "${ORALFM_SRC:-}" ] || pull "$f" || true
    fetch "$url" "$f" "$sum" || {
      echo "Cannot get reference $f. Copy data/external/ehomd/ from the test bundle" \
           "(HOMD_16S_rRNA_RefSeq_V16.03.fasta, .qiime.taxonomy, ecoli_16S_J01859.fa), or set ORALFM_SRC" >&2
      return 1; }
  done
}

meta_files() {  # meta_files：设置 CATALOG、RUN_META。用户给了 --catalog / --run-meta 就用它们；
  # 否则用全量元数据，没有全量再用测试子集（make_test_bundle.sh 打进测试包）。元数据由 metadata/ 模块生成，这里只读
  local full_c=data/external/catalog/oral_catalog.tsv full_r=data/preprocess/metadata/run_metadata.tsv
  local test_c=data/preprocess/metadata/test/oral_catalog.tsv test_r=data/preprocess/metadata/test/run_metadata.tsv
  if [ -z "${CATALOG:-}" ]; then
    if [ -s "$full_c" ]; then CATALOG=$full_c; elif [ "$N" != 0 ]; then CATALOG=$test_c; else CATALOG=$full_c; fi
  fi
  if [ -z "${RUN_META:-}" ]; then
    if [ -s "$full_r" ]; then RUN_META=$full_r; elif [ "$N" != 0 ]; then RUN_META=$test_r; else RUN_META=$full_r; fi
  fi
  local f
  for f in "$CATALOG" "$RUN_META"; do
    [ -s "$f" ] || { echo "Missing metadata file $f" >&2
                     echo "  Full run: generate it with scripts/preprocess/metadata/ (see preprocess/README.md)." >&2
                     echo "  Test run: copy data/preprocess/metadata/test/ from the test bundle, or pass --catalog / --run-meta." >&2
                     exit 1; }
  done
  echo "Metadata: catalog $CATALOG; run table $RUN_META"
}

test_runs() {  # test_runs 项目号 类型(16S|WGS) 最少碱基数：从 CATALOG / RUN_META 取该项目最小的 N 个 run
  # 写 $OUT/catalog_类型.tsv（该项目的 catalog 行）、runs_类型.txt，并补 $OUT/run_meta.tsv
  local p=$1 type=$2 minb=$3 strat
  strat=$([ "$type" = 16S ] && echo AMPLICON || echo WGS)
  # catalog：表头 + 该项目的行（s01 prepare 按列名读，保留全部列）
  awk -F'\t' -v p="$p" 'NR==1 {for (i = 1; i <= NF; i++) if ($i == "study_accession") c = i; print; next}
                         $c == p' "$CATALOG" > "$OUT/catalog_$type.tsv"
  # 只挑 run_metadata 里 keep=1 的 run，和正式流程的筛选一致；按碱基数从小到大取 N 个
  awk -F'\t' -v s="$strat" -v m="$minb" '
    NR==FNR { if (FNR == 1) { for (i = 1; i <= NF; i++) k[$i] = i; next }
              if ($k["keep"] == 1) keep[$k["run_accession"]]; next }
    FNR==1  { for (i = 1; i <= NF; i++) c[$i] = i; next }
    ($c["run_accession"] in keep) && $c["library_strategy"] == s && $c["instrument_platform"] == "ILLUMINA" &&
      $c["fastq_ftp"] != "" && $c["is_human"] == "yes" && $c["base_count"] >= m {print $c["base_count"], $c["run_accession"]}' \
    "$RUN_META" "$OUT/catalog_$type.tsv" | sort -n | awk -v n="$N" 'NR<=n {print $2}' > "$OUT/runs_$type.txt"
  [ -s "$OUT/runs_$type.txt" ] || { echo "No usable $type run with keep=1 for $p in $CATALOG"; exit 1; }
  echo "$type test runs ($p): $(paste -sd' ' "$OUT/runs_$type.txt")"
  [ -f "$OUT/run_meta.tsv" ] || printf "run_accession\tstudy_accession\tlibrary_strategy\tkeep\n" > "$OUT/run_meta.tsv"
  awk -F'\t' -v OFS='\t' 'NR==FNR {k[$1]; next}
    FNR==1 {for (i = 1; i <= NF; i++) c[$i] = i; next}
    ($c["run_accession"] in k) {print $c["run_accession"], $c["study_accession"], $c["library_strategy"], $c["keep"]}' \
    "$OUT/runs_$type.txt" "$RUN_META" >> "$OUT/run_meta.tsv"
}

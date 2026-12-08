#!/usr/bin/env bash
# 元数据：参考库 + ENA 口腔样本总清单（m01）+ 样本 / run / study 元数据（m02）。先运行 install.sh。
# 用法:
#   bash scripts/preprocess/metadata/download.sh         # 正式：参考库 + m01 + m02（联网查询，约几小时）
#   bash scripts/preprocess/metadata/download.sh refs    # 只下载参考库（eHOMD、大肠杆菌 16S）
# 选项: --env 环境名（默认 oralstream）
source "$(dirname "$0")/../../common.sh"
source "$(dirname "$0")/../lib.sh"
ENV=oralstream; MODE=all
while [ $# -gt 0 ]; do
  case $1 in
    refs|all) MODE=$1 ;;
    --env) ENV=$2; shift ;;
    -h|--help) sed -n 2,7p "$0"; exit 0 ;;
    *) echo "Unknown argument $1"; exit 1 ;;
  esac
  shift
done
pre_env "$ENV" || exit 1
P=$SCRIPTS/preprocess
cd "$ROOT"

# 参考库 16S 注释（s02）和宏基因组注释（s01 WGS）共用，所以放在元数据这一步先下好
pre_refs
[ "$MODE" = refs ] && { echo "References done: data/external/ehomd/"; exit 0; }

# 正式：ENA 口腔样本总清单（m01）和样本 / run / study 元数据（m02），都要联网查询，约几小时
python "$P/metadata/m01_build_oral_catalog.py" all
python "$P/metadata/m02_fetch_metadata.py" all
echo "Done: data/external/catalog/oral_catalog.tsv and data/external/metadata_raw/. Next steps: README section 3"

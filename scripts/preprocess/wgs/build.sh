#!/usr/bin/env bash
# 宏基因组建表：WGS 下载 + 挑 16S + 去宿主 + 注释 + 合表。元数据（run 清单）作为输入给定，本脚本不生成。
# 用法:
#   bash scripts/preprocess/wgs/build.sh --test 2    # 测试：取最小 2 个 WGS run 走全流程
#   bash scripts/preprocess/wgs/build.sh             # 正式：完整 WGS 流程
#   bash scripts/preprocess/wgs/build.sh index       # 只下载去宿主索引
# 选项: --env 环境名（默认 oralstream）  --out 测试目录（默认 work/test）
#       --source auto|ena|s3|s3first（默认 auto）
#       --test-wgs 项目号（默认 PRJDB38089）
#       --wgs-stop s16|sketch|host_filter（默认 s16）
#       --catalog 文件 --run-meta 文件   元数据（只读；默认用全量 data/external/catalog/oral_catalog.tsv +
#                                        data/preprocess/metadata/run_metadata.tsv，没有则用测试子集 data/preprocess/metadata/test/）
#       index                              只下载去宿主索引（约 3.3 GB，国内很慢，约 0.2 MB/s）
source "$(dirname "$0")/../../common.sh"
source "$(dirname "$0")/../lib.sh"
ENV=oralstream; CATALOG=; RUN_META=; N=0; OUT=work/test; SRC=auto; PWGS=PRJDB38089; WGS_STOP=s16; MODE=test
while [ $# -gt 0 ]; do
  case $1 in
    index) MODE=index ;;
    --test) N=$2; shift ;;
    --env) ENV=$2; shift ;;
    --out) OUT=$2; shift ;;
    --source) SRC=$2; shift ;;
    --test-wgs) PWGS=$2; shift ;;
    --wgs-stop) WGS_STOP=$2; shift ;;
    --catalog) CATALOG=$2; shift ;;
    --run-meta) RUN_META=$2; shift ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "Unknown argument $1"; exit 1 ;;
  esac
  shift
done
pre_env "$ENV" || exit 1
P=$SCRIPTS/preprocess
cd "$ROOT"

# 去宿主索引：3.3 GB，正式 WGS 必需；测试模式没有时会退回人线粒体小索引
if [ "$MODE" = index ]; then
  mkdir -p data/external/idx
  (cd data/external/idx && "$BIN/deacon" index fetch panhuman-1)
  echo "Host-removal index done: data/external/idx/panhuman-1.k31w15.idx"
  exit 0
fi

# 参考库是处理数据的输入，缺了就下（已有则跳过）
pre_refs
meta_files

if [ "$N" = 0 ]; then
  # 正式模式：全量 WGS，run 清单来自 CATALOG；需要完整去宿主索引
  [ -f data/external/idx/panhuman-1.k31w15.idx ] || { echo "Full host-removal index missing; run first: bash $0 index"; exit 1; }
  mkdir -p "$OUT"
  python "$P/s16/s01_stream_pipeline.py" prepare --out "$OUT" --type WGS --catalog "$CATALOG"
  echo "s01 prepare done ($OUT/). Next run: python $P/s16/s01_stream_pipeline.py run --out $OUT --bin $BIN --type WGS --wgs-stop $WGS_STOP --deacon-index data/external/idx/panhuman-1.k31w15.idx"
  exit 0
fi

# 测试模式：从元数据里取 WGS 项目最小的 N 个 run 走 WGS 流程
mkdir -p "$OUT"
RUN=(python "$P/s16/s01_stream_pipeline.py" run --out "$OUT" --bin "$BIN" --s16-bin "$BIN" --source "$SRC" --min-free-gb 5)
test_runs "$PWGS" WGS 1000000

# 去宿主索引：有完整索引就用；否则用人线粒体建一个小索引，只够测试流程
IDX=${DEACON_IDX:-data/external/idx/panhuman-1.k31w15.idx}
if [ ! -f "$IDX" ]; then
  IDX=$OUT/chrM.idx
  fetch https://www.ebi.ac.uk/ena/browser/api/fasta/J01415.2 "$OUT/chrM.fa"
  [ -f "$IDX" ] || deacon index build -o "$IDX" "$OUT/chrM.fa"
fi

python "$P/s16/s01_stream_pipeline.py" prepare --out "$OUT" --type WGS --catalog "$OUT/catalog_WGS.tsv" --runs "$OUT/runs_WGS.txt"
"${RUN[@]}" --type WGS --wgs-stop "$WGS_STOP" --deacon-index "$IDX"
python "$P/wgs/w01_merge_wgs16s.py" --out "$OUT" --run-meta "$OUT/run_meta.tsv"

# 自检：输出表的行数
python - "$OUT" <<'PY'
import gzip, sys
out = sys.argv[1]
for k in ("genus", "species"):
    f = f"{out}/tables_wgs/{k}_counts.tsv.gz"
    n = sum(1 for _ in gzip.open(f, "rt")) - 1
    print(f"{f}: {n} rows")
PY
echo "WGS test done: $OUT"

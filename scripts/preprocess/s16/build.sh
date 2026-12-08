#!/usr/bin/env bash
# 16S 扩增子建表：下载测序数据 + 质控 + 建表 + 推断可变区。元数据（run 清单）作为输入给定，本脚本不生成。
# 用法:
#   bash scripts/preprocess/s16/build.sh --test 2    # 测试：取最小 2 个 16S run 走全流程
#   bash scripts/preprocess/s16/build.sh             # 正式：完整 16S 流程
# 选项: --env 环境名（默认 oralstream）  --out 测试目录（默认 work/test）
#       --source auto|ena|s3|s3first（默认 auto：有 ENA 链接走 ENA，否则 S3）
#       --test-16s 项目号（默认 PRJNA731147）
#       --catalog 文件 --run-meta 文件   元数据（只读；默认用全量 data/external/catalog/oral_catalog.tsv +
#                                        data/preprocess/metadata/run_metadata.tsv，没有则用测试子集 data/preprocess/metadata/test/）
source "$(dirname "$0")/../../common.sh"
source "$(dirname "$0")/../lib.sh"
ENV=oralstream; CATALOG=; RUN_META=; N=0; OUT=work/test; SRC=auto; P16=PRJNA731147
while [ $# -gt 0 ]; do
  case $1 in
    --test) N=$2; shift ;;
    --env) ENV=$2; shift ;;
    --out) OUT=$2; shift ;;
    --source) SRC=$2; shift ;;
    --test-16s) P16=$2; shift ;;
    --catalog) CATALOG=$2; shift ;;
    --run-meta) RUN_META=$2; shift ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "Unknown argument $1"; exit 1 ;;
  esac
  shift
done
pre_env "$ENV" || exit 1
P=$SCRIPTS/preprocess
cd "$ROOT"

# 参考库（eHOMD 注释、大肠杆菌 16S 推断区段）是处理数据的输入，缺了就下（已有则跳过）
pre_refs
meta_files

if [ "$N" = 0 ]; then
  # 正式模式：全量 16S，run 清单来自 CATALOG
  mkdir -p "$OUT"
  python "$P/s16/s01_stream_pipeline.py" prepare --out "$OUT" --type 16S --catalog "$CATALOG"
  echo "s01 prepare done ($OUT/). Next run:"
  echo "  python $P/s16/s01_stream_pipeline.py run --out $OUT --bin $BIN --type 16S --dl-workers 8 --proc-workers 2"
  exit 0
fi

# 测试模式：从元数据里取一个公开口腔项目最小的 N 个 16S run 跑全流程
mkdir -p "$OUT"
RUN=(python "$P/s16/s01_stream_pipeline.py" run --out "$OUT" --bin "$BIN" --s16-bin "$BIN" --source "$SRC" --min-free-gb 5)
test_runs "$P16" 16S 5000000
python "$P/s16/s01_stream_pipeline.py" prepare --out "$OUT" --type 16S --catalog "$OUT/catalog_16S.tsv" --runs "$OUT/runs_16S.txt"
"${RUN[@]}" --type 16S
python "$P/s16/s02_build_tables.py" build --out "$OUT" --bin "$BIN" --studies "$P16" --min-unit-runs 1 \
  --run-meta "$OUT/run_meta.tsv" --screen "$OUT/run_16s_screen.tsv" --merge
python "$P/s16/s03_infer_region.py" --indir "$OUT/16S" --out "$OUT/region_inferred.tsv"

# 自检：输出表的行数
python - "$OUT" <<'PY'
import gzip, sys
out = sys.argv[1]
for k in ("genus", "species"):
    f = f"{out}/tables/{k}_counts.tsv.gz"
    n = sum(1 for _ in gzip.open(f, "rt")) - 1
    print(f"{f}: {n} rows")
PY
echo "16S test done: $OUT"

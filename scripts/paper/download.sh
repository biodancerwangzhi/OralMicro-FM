#!/usr/bin/env bash
# paper 模块的数据：评测集（任务表 + 丰度特征）和三个已有模型（MGM、MGM2、Waypoint）的代码与权重。
# 用法:
#   ORALFM_SRC=oralfm-lan:OralMicro-FM bash scripts/paper/download.sh --test   # 测试：只取评测集（33 MB）、
#       Waypoint-6m（41 MB）和 MGM2 small（21 MB），并复算一个探针分数（site 任务 CLR，应为 0.5987）
#   ORALFM_SRC=... HF_TOKEN=hf_xxx bash scripts/paper/download.sh              # 全部（约 3 GB）
#   加 --results 另取 bench/results（1.4 GB，画图用的已有评测结果）
# 来源:
#   评测集、results   项目自己生成，从 ORALFM_SRC 复制（见 scripts/common.sh）
#   MGM / MGM2 / waypoint 代码   GitHub，固定到论文所用 commit（bench/notebooks/env/models.tsv）
#   MGM2 / Waypoint 权重         HuggingFace，固定 revision；Waypoint 需要先在网页上同意条款，
#                                再把 token 放在环境变量 HF_TOKEN（不要写进任何文件）
# 国内机器: HF_ENDPOINT=https://hf-mirror.com  GH_PROXY=https://ghfast.top/
# NTv3（MGM2 序列输入的对照用）不自动下载：许可禁止转发，需自己在 HF 申请 InstaDeepAI/NTv3_650M_pre。
source "$(dirname "$0")/../common.sh"
TEST=0; RESULTS=0
while [ $# -gt 0 ]; do
  case $1 in
    --test) TEST=1 ;;
    --results) RESULTS=1 ;;
    -h|--help) sed -n 2,15p "$0"; exit 0 ;;
    *) echo "未知参数 $1"; exit 1 ;;
  esac
  shift
done
cd "$ROOT"
M=models/external
HF=${HF_ENDPOINT:-https://huggingface.co}
MGM2_REV=54bae7e240033eab2a52019a910038e9ab0605a3      # 2026-07-15 版（model.ckpt），之后的版本改了格式
declare -A WP_REV=([6m]=2f14877d9ed09b7354dbd205bd426d94da3d616c [45m]=1664ab5ec88b4bdf571f2512968f99dc222ce0ac
                   [170m]=eb7d87184a73d5c0475379c408c7412cd0514678)
WP_FILES="config.json generation_config.json LICENSE.txt NOTICE.txt README.md taxon_std_means.csv
          tokenization_taxonomic.py tokenizer_config.json token_std_means.parquet training_args.bin vocab.json
          model.safetensors"

hf_get() {  # hf_get 仓库 revision 文件 目标 [md5]
  CURL_AUTH=${HF_TOKEN:+"Authorization: Bearer $HF_TOKEN"} fetch "$HF/$1/resolve/$2/$3" "$4" "${5:-}"
}
md5_of() {  # models.tsv 里记录的权重 md5
  awk -F'\t' -v k="$1" '$1 == k {print $5}' "$SCRIPTS/paper/bench/notebooks/env/models.tsv"
}
git_at() {  # git_at 仓库URL 目录 commit；GitHub 连不上时改从 ORALFM_SRC 复制同一 commit 的目录
  need_cmd git
  if [ ! -d "$2/.git" ] && ! git clone -q "${GH_PROXY:-}$1" "$2"; then
    rm -rf "$2"; echo "GitHub 不通，改从 ORALFM_SRC 复制 $2" >&2
    pull "$2" || return 1
  fi
  git -C "$2" checkout -q "$3" && echo "$2 @ ${3:0:7}"
}

# 1. 评测集：我们的 16S 表（9 个任务）、MGnify 表（5 个任务）、宏基因组测试集
BENCH=(data/preprocess/bench/tasks data/preprocess/bench/feat data/preprocess/bench/run_meta_joined.parquet
       data/preprocess/bench/dup_groups.tsv)
[ "$TEST" = 1 ] || BENCH+=(data/preprocess/bench/mgnify_oral_analyses.tsv data/preprocess/bench_mgnify/tasks
                            data/preprocess/bench_mgnify/feat data/preprocess/bench_mgnify/run_meta_joined.parquet
                            data/preprocess/bench_wgs)
for p in "${BENCH[@]}"; do [ -e "$p" ] || pull "$p"; done
[ "$RESULTS" = 1 ] && { [ -d bench/results ] || pull bench/results; }

# 2. 已有模型
WP_SIZES="6m 45m 170m"; MGM2_SIZES="small medium large xlarge"
[ "$TEST" = 1 ] && { WP_SIZES=6m; MGM2_SIZES=small; }
if [ "$TEST" = 0 ]; then
  git_at https://github.com/HUST-NingKang-Lab/MGM.git $M/MGM bee1469fe13116d1d09e74a6169b29f6cd5a3c26
  git_at https://github.com/Outpost-Bio/waypoint.git $M/waypoint f45eee6d07a480bfc90f84ab8082bbc969dec15d
fi
git_at https://github.com/HUST-NingKang-Lab/MGM2.git $M/MGM2 3b7ac1e681ab14a3964047a2f9eaaf02760b4a0d
for s in $MGM2_SIZES; do
  hf_get LudensZhang/MGM2 $MGM2_REV models/$s/config.json $M/MGM2_hf/models/$s/config.json
  hf_get LudensZhang/MGM2 $MGM2_REV models/$s/model.ckpt $M/MGM2_hf/models/$s/model.ckpt "$(md5_of MGM2_hf/models/$s)"
done
for f in README.md manifest.json embeddings/taxonomy_fallback.h5 embeddings/reference_ntv3_embeddings.h5; do
  [ "$TEST" = 1 ] && [ "$f" = embeddings/reference_ntv3_embeddings.h5 ] && continue   # 1.4 GB，测试不用
  hf_get LudensZhang/MGM2 $MGM2_REV $f $M/MGM2_hf/$f
done
[ -n "${HF_TOKEN:-}" ] || echo "提示：没有设置 HF_TOKEN，Waypoint 权重（受限仓库）可能下载失败"
for s in $WP_SIZES; do
  for f in $WP_FILES; do
    sum=; [ "$f" = model.safetensors ] && sum=$(md5_of Waypoint_hf/Waypoint-$s)
    hf_get outpost-bio/Waypoint-$s "${WP_REV[$s]}" $f $M/Waypoint_hf/Waypoint-$s/$f "$sum"
  done
done

# 3. 测试：用 fm-bench 环境复算 site 任务的 CLR 探针，写到临时目录，不碰 bench/results
[ "$TEST" = 1 ] || { echo "完成。"; exit 0; }
PY=
for d in "$HOME/miniconda3/envs/fm-bench" "$HOME/micromamba/root/envs/fm-bench"; do
  [ -x "$d/bin/python" ] && { PY=$d/bin/python; break; }
done
[ -n "$PY" ] || { echo "没有 fm-bench 环境，先运行 bash scripts/paper/install.sh"; exit 1; }
RES_T=$(mktemp -d)
ORALFM_HOME=$ROOT BENCH_DIR=$ROOT/bench BENCH_RES=$RES_T "$PY" "$SCRIPTS/paper/bench/probe.py" \
  --feats clr:species:base --tasks site --splits grp --jobs 4 | tee "$RES_T/probe.log"
echo "site grp 参考值 0.5987（论文所用结果）；结果目录 $RES_T"
"$PY" - "$ROOT" <<'PY'
import sys, json, struct, h5py
root = sys.argv[1] + "/models/external"
with open(f"{root}/Waypoint_hf/Waypoint-6m/model.safetensors", "rb") as f:   # safetensors 头：8 字节长度 + JSON
    head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
print("Waypoint-6m 张量", len(head) - ("__metadata__" in head), "个")
with h5py.File(f"{root}/MGM2_hf/embeddings/taxonomy_fallback.h5") as f:
    print("MGM2 taxonomy_fallback:", list(f)[:4])
PY

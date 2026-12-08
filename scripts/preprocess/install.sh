#!/usr/bin/env bash
# 安装 preprocess 模块的环境（conda；没有 conda 时自动装 micromamba 到 ~/micromamba）
# 用法: bash scripts/preprocess/install.sh [环境名，默认 oralstream]
# 数据下载和建表见 metadata/download.sh、s16/build.sh、wgs/build.sh
source "$(dirname "$0")/../common.sh"
ENV=${1:-oralstream}

step "[1/3] Conda env $ENV"
load_versions preprocess
mk_env "$ENV" "${CONDA_PKGS[@]}"
BIN=$ENV_BIN

step "[2/3] Checking tools in $BIN"
for t in vsearch fasterq-dump deacon bbduk.sh java pigz sylph; do
  [ -x "$BIN/$t" ] || { echo "Missing $t"; exit 1; }
  echo "    found $t"
done
# 自检：工具版本 + Python 依赖（只查环境，不依赖脚本目录结构）
echo "    $("$BIN/vsearch" --version 2>&1 | sed -n 1p)"
echo "    $("$BIN/deacon" --version)"
echo "    $("$BIN/sylph" --version)"

step "[3/3] Checking Python packages"
"$BIN/python" - <<'PY' || exit 1
import importlib.util, sys
miss = [m for m in ("requests", "numpy", "scipy", "pandas", "openpyxl", "sqlite3")
        if importlib.util.find_spec(m) is None]
print("    Missing Python packages: " + " ".join(miss) if miss else "    Python packages OK")
sys.exit(1 if miss else 0)
PY
step "Install done in $((SECONDS / 60))m$((SECONDS % 60))s. Usage: export PATH=$BIN:\$PATH"

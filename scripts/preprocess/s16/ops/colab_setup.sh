#!/usr/bin/env bash
# Colab / 云服务器一键安装 s01_stream_pipeline.py 所需工具
# 用法: bash scripts/preprocess/s16/ops/colab_setup.sh [索引目录，默认 /content/idx]
set -euo pipefail
IDX_DIR=${1:-/content/idx}
MM=$HOME/micromamba
if [ ! -x "$MM/bin/micromamba" ]; then
  mkdir -p "$MM/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$MM" bin/micromamba
fi
export MAMBA_ROOT_PREFIX=$MM/root
"$MM/bin/micromamba" create -y -n oralstream -c conda-forge -c bioconda \
  python=3.12 vsearch=2.32.0 sylph=1.0.0 deacon=0.18.0 sra-tools=3.4.1 pigz=2.8
BIN=$MAMBA_ROOT_PREFIX/envs/oralstream/bin
mkdir -p "$IDX_DIR"
# 人泛基因组宿主索引（WGS 去宿主用，约 3–4 GB）
[ -n "$(ls "$IDX_DIR"/*.idx 2>/dev/null)" ] || (cd "$IDX_DIR" && "$BIN/deacon" index fetch panhuman-1)
echo "BIN=$BIN"
ls -la "$IDX_DIR"

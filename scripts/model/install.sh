#!/usr/bin/env bash
# 安装 model 模块（预训练 c02、嵌入 c03）的环境，版本与 LAN 上的 fm-bench 一致
# 用法: bash scripts/model/install.sh [环境名，默认 oralfm]
# 国内机器（Cloud Studio）建议:
#   TORCH_INDEX=https://mirrors.nju.edu.cn/pytorch/whl/cu126 PIP_INDEX=https://mirrors.ustc.edu.cn/pypi/simple \
#     bash scripts/model/install.sh
# 没有 GPU: TORCH_INDEX=https://download.pytorch.org/whl/cpu（装 2.14.1+cpu）
source "$(dirname "$0")/../common.sh"
ENV=${1:-oralfm}

step "[1/3] Conda env $ENV"
load_versions model   # 版本见 scripts/VERSIONS.md
mk_env "$ENV" "${CONDA_PKGS[@]}"

step "[2/3] Python packages"
pip_torch "$TORCH_VER"
pipi "${PIP_PKGS[@]}"

# 自检：只查环境里的包和 GPU，不 import 项目脚本（训练小测试需要语料，见 download.sh 最后的提示）
step "[3/3] Checking packages and GPU"
"$ENV_BIN/python" - <<'EOF' || exit 1
import importlib.util, sys
miss = [m for m in ("torch", "numpy", "pandas", "scipy", "sklearn") if importlib.util.find_spec(m) is None]
if miss:
    sys.exit("    Missing Python packages: " + " ".join(miss))
import torch, numpy, pandas
print("    torch", torch.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"    GPU {p.name} {p.total_memory / 2**30:.0f} GB, capability {p.major}.{p.minor}",
          "(bf16)" if p.major >= 8 else "(no bf16; c02 falls back to fp16)")
else:
    print("    No usable GPU (only --device cpu --smoke will run)")
EOF
step "Install done in $((SECONDS / 60))m$((SECONDS % 60))s. Python: $ENV_BIN/python"

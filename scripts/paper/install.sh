#!/usr/bin/env bash
# 安装 paper 模块（评测、画图）的环境，版本全部取自 scripts/VERSIONS.md 的 paper 小节
# （那里的 pip 表由 LAN 上实际环境的 lock 文件生成）
# 用法: bash scripts/paper/install.sh                  # 只装 fm-bench（探针、画图、我们的模型）
#       bash scripts/paper/install.sh mgm mgm2 waypoint  # 另装三个已有模型的环境 fm-mgm / fm-mgm2 / fm-waypoint
# 镜像变量（TORCH_INDEX、PIP_INDEX、CONDA_MIRROR）见 scripts/common.sh
# MGM2 和 Waypoint 的代码、权重用 download.sh models 下载
source "$(dirname "$0")/../common.sh"

env_pips() {  # env_pips 环境 [nodeps]：VERSIONS.md 里 paper 第二个表中该环境的列，输出 包==版本
  # 第二个参数为 nodeps 时只输出标了“--no-deps”的包，否则只输出没标的
  awk -v env="$1" -v want="${2:-}" -F'|' '
    /^## / { insec = ($0 ~ /^## paper/); ntab = 0; col = 0; next }
    !insec { next }
    !/^\|/ { if (intab) { intab = 0 }; next }
    { if (!intab) { intab = 1; ntab++ } }
    ntab != 2 { next }
    { for (i = 2; i < NF; i++) { f[i] = $i; gsub(/^[ \t]+|[ \t]+$/, "", f[i]) }
      if (!col) { for (i = 2; i < NF; i++) if (f[i] == env) col = i; next }
      v = f[col]; nd = (v ~ /no-deps/); sub(/（.*/, "", v)
      if (v ~ /^[0-9]/ && nd == (want == "nodeps")) print f[2] "==" v }' "$VERSIONS"
}

install_env() {  # install_env 环境名
  local e=$1
  step "Env $e"
  mk_env "$e" "${CONDA_PKGS[@]}"
  pip_torch "$TORCH_VER"
  local req nd
  req=$(env_pips "$e"); nd=$(env_pips "$e" nodeps)
  [ -n "$req" ] || { echo "No column $e in the paper pip table of $VERSIONS" >&2; exit 1; }
  echo "    $e: $(echo "$req" | wc -l) pinned pip packages${nd:+, plus --no-deps: $(echo $nd)}"
  echo "$req" > "/tmp/$e.req.txt"
  pipi -r "/tmp/$e.req.txt"
  [ -z "$nd" ] || pipi --no-deps $nd
}

for m in "$@"; do
  case $m in mgm|mgm2|waypoint) ;; *) echo "Unknown model $m (choose from mgm mgm2 waypoint)"; exit 1 ;; esac
done
load_versions paper   # 版本见 scripts/VERSIONS.md 的 paper 小节
install_env fm-bench
for m in "$@"; do install_env "fm-$m"; done

# 自检：只 import 各环境里的第三方包，不依赖项目脚本目录
step "Checking packages"
"$ENVS_DIR/fm-bench/bin/python" -c "import xgboost, h5py, matplotlib, sklearn, pandas; print('    fm-bench ok')"
for m in "$@"; do
  P=$ENVS_DIR/fm-$m/bin/python
  case $m in
    mgm) "$P" -c "import mgm, transformers; print('    fm-mgm ok, transformers', transformers.__version__)" ;;
    mgm2) "$P" -c "import pytorch_lightning, h5py, pandas; print('    fm-mgm2 ok, pandas', pandas.__version__)" ;;
    waypoint) "$P" -c "import waypoint_bio, transformers; print('    fm-waypoint ok, transformers', transformers.__version__)" ;;
  esac
done
step "Install done in $((SECONDS / 60))m$((SECONDS % 60))s"

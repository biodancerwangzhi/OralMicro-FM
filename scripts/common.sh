# 各模块 install.sh / download.sh / build.sh 共用的函数。用 source 引入，不单独运行。
# 可选镜像（国内机器如 Cloud Studio 建议设置）：
#   PIP_INDEX     pip 源，如 https://mirrors.ustc.edu.cn/pypi/simple
#   TORCH_INDEX   torch 源，默认 https://download.pytorch.org/whl/cu126；
#                 国内 https://mirrors.nju.edu.cn/pytorch/whl/cu126；无 GPU 用 .../whl/cpu
#   CONDA_MIRROR  conda 源前缀，如 https://mirrors.ustc.edu.cn/anaconda/cloud
#   HF_ENDPOINT   HuggingFace 镜像，如 https://hf-mirror.com
#   GH_PROXY      GitHub 代理前缀，如 https://ghfast.top/（拼在 https://github.com/... 前面）
set -euo pipefail
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ORALFM_HOME:-$(dirname "$SCRIPTS")}

VERSIONS=$SCRIPTS/VERSIONS.md

load_versions() {  # load_versions 小节名：读 VERSIONS.md 该小节第一个表，设置 CONDA_PKGS、PIP_PKGS（数组）和 TORCH_VER
  # 用 awk 解析，不依赖 python（装环境前机器上可能还没有 python）
  [ -f "$VERSIONS" ] || { echo "Missing $VERSIONS" >&2; exit 1; }
  local rows; rows=$(awk -v sec="$1" '
    /^## / { h = substr($0, 4)                       # 标题以小节名开头，后面不能紧跟字母数字
             insec = (index(h, sec) == 1 && substr(h, length(sec) + 1, 1) !~ /[A-Za-z0-9_-]/)
             intab = 0; next }
    !insec || done[sec] { next }
    /^\|/ { intab++
            if (intab <= 2) next                     # 表头和分隔行
            n = split($0, c, "|")
            for (i = 2; i <= 4; i++) { gsub(/^[ \t]+|[ \t]+$/, "", c[i]) }
            k = split(c[2], names, "、")
            for (j = 1; j <= k; j++) print c[4], names[j], c[3]
            next }
    intab > 0 { done[sec] = 1 }                       # 第一个表结束
  ' "$VERSIONS")
  [ -n "$rows" ] || { echo "No package table for section '$1' in $VERSIONS" >&2; exit 1; }
  CONDA_PKGS=(); PIP_PKGS=(); TORCH_VER=
  local how name ver
  while read -r how name ver; do
    [ "$ver" = 不固定 ] && ver=
    case $how in
      conda) CONDA_PKGS+=("$name${ver:+=$ver}") ;;
      pip)   PIP_PKGS+=("$name${ver:+==$ver}") ;;
      torch) TORCH_VER=${ver%%+*} ;;
      *) echo "Unknown install method '$how' for $name in $VERSIONS" >&2; exit 1 ;;
    esac
  done <<< "$rows"
  TORCH_VER=${TORCH:-$TORCH_VER}
  echo "    versions from $VERSIONS [$1]: ${#CONDA_PKGS[@]} conda, ${#PIP_PKGS[@]} pip${TORCH_VER:+, torch $TORCH_VER}"
}

step() {  # step 说明：带时间戳的进度行
  echo "[$(date +%H:%M:%S)] ==> $*"
}

run_hb() {  # run_hb 缓存目录 命令...：后台跑命令，每 30 秒报一次已用时间和缓存目录里新增的包数
  local pkgs=$1 mark pid t0=$SECONDS n=0 rc=0; shift
  mark=$(mktemp); mkdir -p "$pkgs"
  "$@" & pid=$!
  trap 'kill $pid 2>/dev/null; rm -f "$mark"; exit 130' INT TERM
  while kill -0 "$pid" 2>/dev/null; do
    sleep 1; n=$((n + 1))
    if [ $((n % 30)) = 0 ]; then
      echo "[$(date +%H:%M:%S)]     still running ($(( (SECONDS - t0) / 60 ))m$(( (SECONDS - t0) % 60 ))s);" \
           "new packages in cache: $(find "$pkgs" -mindepth 1 -maxdepth 1 -newer "$mark" 2>/dev/null | wc -l)"
    fi
  done
  wait "$pid" || rc=$?
  trap - INT TERM; rm -f "$mark"
  echo "[$(date +%H:%M:%S)]     finished in $(( (SECONDS - t0) / 60 ))m$(( (SECONDS - t0) % 60 ))s (exit $rc)"
  return $rc
}

need_cmd() {  # need_cmd 命令 apt包名：缺少时，root 用户自动 apt 安装
  command -v "$1" >/dev/null && return
  if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
    step "Installing $1 with apt-get"
    apt-get update -qq && apt-get install -y -qq "${2:-$1}"
  else
    echo "Missing command $1; install it first (apt package ${2:-$1})"; exit 1
  fi
}

mk_env_fail() {
  echo "Failed to build env $1. 'Killed' usually means out of memory (the old conda solver needs >8 GB;" \
       "micromamba is the default). 'Bus error' usually means a corrupt binary or a full disk (check df -h)." \
       "For download timeouts set CONDA_MIRROR" >&2
  exit 1
}

env_missing() {  # env_missing 环境目录 conda包...：输出 conda-meta 里还没有的包（按包名，不比版本）
  local d=$1 spec; shift
  for spec in "$@"; do
    compgen -G "$d/conda-meta/${spec%%[=<>]*}-[0-9]*.json" >/dev/null || echo "$spec"
  done
}

mk_env() {  # mk_env 环境名 conda包...  建好后设置 ENV_BIN、ENVS_DIR
  # 环境不存在就新建；已存在则只补装 conda-meta 里缺的包（改了包列表后重跑即可，不必删环境）
  # 默认用 micromamba（装在 ~/micromamba，求解快、内存小）；USE_CONDA=1 改用已有的 conda
  local name=$1; shift
  local ch=(-c conda-forge -c bioconda) miss
  [ -n "${CONDA_MIRROR:-}" ] && ch=(-c "$CONDA_MIRROR/conda-forge" -c "$CONDA_MIRROR/bioconda")
  step "Env $name: ${#} conda packages, channels ${ch[*]}"
  if [ "${USE_CONDA:-0}" = 1 ] && command -v conda >/dev/null; then
    local base; base=$(conda info --base)
    ENVS_DIR=$base/envs; ENV_BIN=$ENVS_DIR/$name/bin
    echo "    tool: conda ($base)"
    if [ ! -x "$ENV_BIN/python" ]; then
      step "Creating env $name (solve + download + install; usually 2-10 min)"
      echo "    packages: $*"
      run_hb "$base/pkgs" conda create -y -n "$name" --override-channels "${ch[@]}" "$@" \
        || { conda env remove -y -n "$name" >/dev/null 2>&1; mk_env_fail "$name"; }
    else
      miss=$(env_missing "$ENVS_DIR/$name" "$@")
      if [ -n "$miss" ]; then
        step "Env $name exists; adding missing packages: $(echo $miss)"
        run_hb "$base/pkgs" conda install -y -n "$name" --override-channels "${ch[@]}" $miss || mk_env_fail "$name"
      else
        echo "    env $name exists with all packages; nothing to install"
      fi
    fi
  else
    local mm=$HOME/micromamba
    # 二进制存在但跑不起来（下载中断被截断、磁盘满时常见，表现为 Bus error）就重新下载
    if [ -x "$mm/bin/micromamba" ] && ! "$mm/bin/micromamba" --version >/dev/null 2>&1; then
      echo "    $mm/bin/micromamba exists but does not run (truncated download?); re-downloading"
      rm -f "$mm/bin/micromamba"
    fi
    if [ ! -x "$mm/bin/micromamba" ]; then
      need_cmd curl; need_cmd bzip2
      step "Downloading micromamba to $mm"
      mkdir -p "$mm/bin"
      local tmp; tmp=$(mktemp -d)
      curl -fL --retry 5 --retry-delay 5 -o "$tmp/mm.tar.bz2" \
           https://micro.mamba.pm/api/micromamba/linux-64/latest \
        && tar -xjf "$tmp/mm.tar.bz2" -C "$tmp" bin/micromamba \
        && "$tmp/bin/micromamba" --version >/dev/null \
        || { rm -rf "$tmp"; echo "Failed to download a working micromamba. Check network and free disk space (df -h $HOME /tmp)" >&2; exit 1; }
      mv "$tmp/bin/micromamba" "$mm/bin/micromamba"; rm -rf "$tmp"
    fi
    export MAMBA_ROOT_PREFIX=$mm/root
    ENVS_DIR=$MAMBA_ROOT_PREFIX/envs; ENV_BIN=$ENVS_DIR/$name/bin
    echo "    tool: micromamba $("$mm/bin/micromamba" --version) ($MAMBA_ROOT_PREFIX)"
    if [ ! -x "$ENV_BIN/python" ]; then
      step "Creating env $name (solve + download + install; usually 2-10 min)"
      echo "    packages: $*"
      run_hb "$MAMBA_ROOT_PREFIX/pkgs" "$mm/bin/micromamba" create -y -n "$name" "${ch[@]}" "$@" \
        || { rm -rf "$ENVS_DIR/$name"; mk_env_fail "$name"; }
    else
      miss=$(env_missing "$ENVS_DIR/$name" "$@")
      if [ -n "$miss" ]; then
        step "Env $name exists; adding missing packages: $(echo $miss)"
        run_hb "$MAMBA_ROOT_PREFIX/pkgs" "$mm/bin/micromamba" install -y -n "$name" "${ch[@]}" $miss || mk_env_fail "$name"
      else
        echo "    env $name exists with all packages; nothing to install"
      fi
    fi
  fi
  echo "    env path: $ENV_BIN"
}

pipi() {  # 在当前 ENV_BIN 的 python 里 pip install
  step "pip install $*"
  "$ENV_BIN/python" -m pip install ${PIP_INDEX:+-i "$PIP_INDEX"} "$@"
}

pip_torch() {  # pip_torch 版本号：从 TORCH_INDEX 装 torch，其余依赖可走 PIP_INDEX
  step "pip install torch==$1 from ${TORCH_INDEX:-https://download.pytorch.org/whl/cu126} (wheel is ~1-3 GB)"
  [ -n "${TORCH_INDEX:-}" ] || echo "    slow? Ctrl+C and rerun with TORCH_INDEX=https://mirrors.nju.edu.cn/pytorch/whl/cu126" \
                                    "PIP_INDEX=https://mirrors.aliyun.com/pypi/simple"
  "$ENV_BIN/python" -m pip install "torch==$1" \
    --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}" ${PIP_INDEX:+--extra-index-url "$PIP_INDEX"}
}

fetch() {  # fetch URL 目标文件 [md5]：断点续传、重试 5 次；给了 md5 就校验
  local url=$1 dst=$2 sum=${3:-}
  mkdir -p "$(dirname "$dst")"
  if [ -s "$dst" ] && { [ -z "$sum" ] || [ "$(md5sum "$dst" | cut -d' ' -f1)" = "$sum" ]; }; then
    echo "Exists: $dst"; return
  fi
  # --retry-all-errors：TLS 断开（curl 35）等也重试；老 curl 没有这个选项就不加
  local ra=; curl --help all 2>/dev/null | grep -q -- --retry-all-errors && ra=--retry-all-errors
  echo "Downloading $url"
  curl -fL --retry 5 --retry-delay 5 $ra -C - $([ -t 2 ] && echo -# || echo -sS) ${CURL_AUTH:+-H "$CURL_AUTH"} -o "$dst.part" "$url" \
    || { echo "Download failed: $url -> $dst" >&2; return 1; }
  mv "$dst.part" "$dst"
  if [ -n "$sum" ] && [ "$(md5sum "$dst" | cut -d' ' -f1)" != "$sum" ]; then
    echo "md5 mismatch: $dst"; return 1
  fi
  echo "Downloaded: $dst"
}

# 项目自己的数据（语料、最终模型、评测集）没有公开下载地址，从 ORALFM_SRC 复制：
#   ORALFM_SRC=/root/oralfm_bundle            本机目录（如上传后解压的 make_test_bundle.sh 打包）
#   ORALFM_SRC=oralfm-lan:OralMicro-FM        ssh 主机上的项目目录（rsync，可断点续传）
#   ORALFM_SRC=https://example.org/oralfm     网址（只能取单个文件，不能取目录）
pull() {  # pull 相对路径...：把 ORALFM_SRC/相对路径 复制到 ROOT/相对路径；失败返回 1
  [ -n "${ORALFM_SRC:-}" ] || { echo "Set ORALFM_SRC first (see comments in scripts/common.sh)"; return 1; }
  local p
  for p in "$@"; do
    mkdir -p "$ROOT/$(dirname "$p")"
    case "$ORALFM_SRC" in
      http://*|https://*) fetch "$ORALFM_SRC/$p" "$ROOT/$p" || return 1 ;;
      *:*) need_cmd rsync; rsync -a --partial "$ORALFM_SRC/$p" "$ROOT/$(dirname "$p")/" || return 1 ;;
      *) [ -e "$ORALFM_SRC/$p" ] || { echo "Not found in ORALFM_SRC: $p" >&2; return 1; }
         cp -a "$ORALFM_SRC/$p" "$ROOT/$(dirname "$p")/" || return 1 ;;
    esac
    echo "Copied: $p"
  done
}

check_md5sums() {  # check_md5sums 目录：按目录里的 MD5SUMS 校验
  (cd "$1" && md5sum -c --quiet MD5SUMS) && echo "md5 OK: $1"
}

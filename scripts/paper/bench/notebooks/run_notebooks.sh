#!/bin/bash
# Execute the notebooks in place, after the compute steps (outputs are saved in the .ipynb).
# usage: bash notebooks/run_notebooks.sh [01 02 03 04]     (default: all four)
# Run after `run_mgnify_bench.sh summary`. The notebooks only read results and plot; they compute nothing heavy.
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
# conda activate/deactivate hooks reference unset variables (e.g. ZSH_VERSION), so switch envs with -u off
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
act fm-bench
export BENCH_DIR=${BENCH_DIR:-~/OralMicro-FM/bench/mgnify}
cd "$(dirname "$0")"
bash freeze_env.sh > /dev/null || echo "freeze_env FAILED"
for k in ${@:-01 02 03 04}; do
  n=$(ls ${k}_*.ipynb 2>/dev/null | head -1); [ -n "$n" ] || { echo "no notebook $k"; continue; }
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fm-bench \
    --ExecutePreprocessor.timeout=1800 $n > /dev/null 2> /tmp/nb_$k.err && echo "$n ok" \
    || { echo "$n FAILED:"; grep -E "Error|error" /tmp/nb_$k.err | tail -3; }
done

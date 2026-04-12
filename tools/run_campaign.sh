#!/usr/bin/env bash
# Run from the repository root in an environment that can import plast and torch.
set -euo pipefail

output=${1:?Usage: tools/run_campaign.sh OUTPUT [WORKERS]}
workers=${2:-8}
python=${PYTHON:-python}
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$output/logs"

"$python" -m scripts.run_pinn_pipelines verify
"$python" -m scripts.run_pinn_pipelines references --output "$output" --reference-workers "$workers"

run_shards() {
    local stage=$1
    local shard pid
    local failed=0
    local pids=()
    for ((shard = 0; shard < workers; shard++)); do
        "$python" -m scripts.run_pinn_pipelines "$stage" --output "$output" \
            --device cpu --workers "$workers" --shard "$shard" \
            > "$output/logs/$stage-$shard.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

run_shards pilot
run_shards full
"$python" -m tools.refine_references "$output" --workers "$workers"
"$python" tools/summarize.py "$output" --require-complete

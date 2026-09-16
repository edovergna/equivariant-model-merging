#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${FIRST_EXPERIMENT_OUTPUT:-results/first_experiment}"
EPOCHS="${FIRST_EXPERIMENT_EPOCHS:-100}"
DATA_SEED="${FIRST_EXPERIMENT_DATA_SEED:-42}"

for architecture in equivariant non_equivariant; do
    for seed in 0 1 2 3 4; do
        "$PYTHON_BIN" main.py \
            --model "$architecture" \
            --seed "$seed" \
            --data_seed "$DATA_SEED" \
            --epochs "$EPOCHS" \
            --output_dir "$OUTPUT_ROOT/checkpoints/$architecture/seed_$seed"
    done
done

"$PYTHON_BIN" interpolate.py \
    --checkpoints_dir "$OUTPUT_ROOT/checkpoints" \
    --output_dir "$OUTPUT_ROOT" \
    --data_seed "$DATA_SEED" \
    --seeds 0 1 2 3 4 \
    --num_alphas 21

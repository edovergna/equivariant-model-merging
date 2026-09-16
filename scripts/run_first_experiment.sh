#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v caffeinate >/dev/null 2>&1 && [[ "${FIRST_EXPERIMENT_CAFFEINATED:-0}" != "1" ]]; then
    export FIRST_EXPERIMENT_CAFFEINATED=1
    exec caffeinate -i "$PROJECT_ROOT/scripts/run_first_experiment.sh" "$@"
fi

cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${FIRST_EXPERIMENT_OUTPUT:-results/first_experiment}"
EPOCHS="${FIRST_EXPERIMENT_EPOCHS:-500}"
PATIENCE="${FIRST_EXPERIMENT_PATIENCE:-50}"
DATA_SEED="${FIRST_EXPERIMENT_DATA_SEED:-42}"
SAVE_INTERMEDIATE="${FIRST_EXPERIMENT_SAVE_INTERMEDIATE:-0}"
SEEDS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19)
SNAPSHOT_EPOCHS=(0 1 2 5 10 20 50 100 200 300 400 500)

for architecture in equivariant non_equivariant; do
    for seed in "${SEEDS[@]}"; do
        RUN_DIR="$OUTPUT_ROOT/checkpoints/$architecture/seed_$seed"
        if [[ -f "$RUN_DIR/model.pth" && "${FIRST_EXPERIMENT_FORCE:-0}" != "1" ]]; then
            echo "Skipping completed run: $architecture seed=$seed"
            continue
        fi
        TRAIN_COMMAND=(
            "$PYTHON_BIN" main.py
            --model "$architecture"
            --seed "$seed"
            --data_seed "$DATA_SEED"
            --epochs "$EPOCHS"
            --patience "$PATIENCE"
            --output_dir "$RUN_DIR"
        )
        if [[ "$SAVE_INTERMEDIATE" == "1" ]]; then
            TRAIN_COMMAND+=(--save_epochs "${SNAPSHOT_EPOCHS[@]}")
        fi
        "${TRAIN_COMMAND[@]}"
    done
done

"$PYTHON_BIN" interpolate.py \
    --checkpoints_dir "$OUTPUT_ROOT/checkpoints" \
    --output_dir "$OUTPUT_ROOT" \
    --data_seed "$DATA_SEED" \
    --seeds "${SEEDS[@]}" \
    --num_alphas 21

if [[ "$SAVE_INTERMEDIATE" == "1" ]]; then
    "$PYTHON_BIN" analyze_intermediate.py \
        --checkpoints_dir "$OUTPUT_ROOT/checkpoints" \
        --output_dir "$OUTPUT_ROOT/intermediate_analysis" \
        --data_seed "$DATA_SEED" \
        --seeds "${SEEDS[@]}" \
        --num_alphas 21
fi

#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v caffeinate >/dev/null 2>&1 && [[ "${PROJECTION_EXPERIMENT_CAFFEINATED:-0}" != "1" ]]; then
    export PROJECTION_EXPERIMENT_CAFFEINATED=1
    exec caffeinate -i "$PROJECT_ROOT/scripts/run_projection_experiment.sh" "$@"
fi

cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${PROJECTION_EXPERIMENT_OUTPUT:-results/shared_projection}"
EPOCHS="${PROJECTION_EXPERIMENT_EPOCHS:-500}"
PATIENCE="${PROJECTION_EXPERIMENT_PATIENCE:-50}"
DATA_SEED="${PROJECTION_EXPERIMENT_DATA_SEED:-42}"
read -r -a HIDDEN_DIMS <<< "${PROJECTION_EXPERIMENT_HIDDEN_DIMS:-8 16 32}"
read -r -a SEEDS <<< "${PROJECTION_EXPERIMENT_SEEDS:-0 1 2 3 4 5 6 7 8 9}"

for hidden_dim in "${HIDDEN_DIMS[@]}"; do
    if (( hidden_dim % 8 != 0 )); then
        echo "Hidden dimension must be a multiple of 8: $hidden_dim" >&2
        exit 1
    fi
    WIDTH_ROOT="$OUTPUT_ROOT/width_$hidden_dim"
    echo "=== Shared hidden width $hidden_dim ==="
    echo "Ambient parameters: $((16 * hidden_dim)); hard-equivariant degrees of freedom: $((2 * hidden_dim))"

    for architecture in shared_equivariant shared_augmented; do
        for seed in "${SEEDS[@]}"; do
            RUN_DIR="$WIDTH_ROOT/checkpoints/$architecture/seed_$seed"
            if [[ -f "$RUN_DIR/model.pth" && "${PROJECTION_EXPERIMENT_FORCE:-0}" != "1" ]]; then
                echo "Skipping completed run: width=$hidden_dim $architecture seed=$seed"
                continue
            fi
            "$PYTHON_BIN" main.py \
                --model "$architecture" \
                --hidden_dim "$hidden_dim" \
                --seed "$seed" \
                --data_seed "$DATA_SEED" \
                --epochs "$EPOCHS" \
                --patience "$PATIENCE" \
                --output_dir "$RUN_DIR"
        done
    done

    "$PYTHON_BIN" analyze_projection_merging.py \
        --checkpoints_dir "$WIDTH_ROOT/checkpoints" \
        --output_dir "$WIDTH_ROOT" \
        --hidden_dim "$hidden_dim" \
        --data_seed "$DATA_SEED" \
        --seeds "${SEEDS[@]}" \
        --num_alphas 21
done

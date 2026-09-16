#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v caffeinate >/dev/null 2>&1 && [[ "${CAPACITY_SWEEP_CAFFEINATED:-0}" != "1" ]]; then
    export CAPACITY_SWEEP_CAFFEINATED=1
    exec caffeinate -i "$PROJECT_ROOT/scripts/run_capacity_sweep.sh" "$@"
fi

cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${CAPACITY_SWEEP_OUTPUT:-results/capacity_sweep}"
EPOCHS="${CAPACITY_SWEEP_EPOCHS:-500}"
PATIENCE="${CAPACITY_SWEEP_PATIENCE:-50}"
DATA_SEED="${CAPACITY_SWEEP_DATA_SEED:-42}"
read -r -a WIDTHS <<< "${CAPACITY_SWEEP_WIDTHS:-1 2 4 8 16 32}"
read -r -a SEEDS <<< "${CAPACITY_SWEEP_SEEDS:-0 1 2 3 4 5 6 7 8 9}"

for hidden_dim in "${WIDTHS[@]}"; do
    WIDTH_ROOT="$OUTPUT_ROOT/width_$hidden_dim"
    echo "=== Hidden width $hidden_dim ($((16 * hidden_dim)) parameters) ==="
    for architecture in equivariant non_equivariant; do
        for seed in "${SEEDS[@]}"; do
            RUN_DIR="$WIDTH_ROOT/checkpoints/$architecture/seed_$seed"
            if [[ -f "$RUN_DIR/model.pth" && "${CAPACITY_SWEEP_FORCE:-0}" != "1" ]]; then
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

    "$PYTHON_BIN" interpolate.py \
        --checkpoints_dir "$WIDTH_ROOT/checkpoints" \
        --output_dir "$WIDTH_ROOT" \
        --hidden_dim "$hidden_dim" \
        --data_seed "$DATA_SEED" \
        --seeds "${SEEDS[@]}" \
        --num_alphas 21
done

"$PYTHON_BIN" analyze_capacity.py \
    --input_dir "$OUTPUT_ROOT" \
    --widths "${WIDTHS[@]}"

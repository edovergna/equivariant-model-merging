#!/usr/bin/env bash
#SBATCH --job-name=equizipit-train
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=18:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [[ ${1:-} == --help || $# -lt 4 || $# -gt 6 ]]; then
    echo "Usage: $0 RUN_ROOT DATASET GROUP PAIR_COUNT [FIRST_PAIR=0] [FIRST_STAGE_FIELDS]"
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
source jobs/_environment.sh
exec "$PYTHON" -m training.paper "$@"

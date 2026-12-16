#!/usr/bin/env bash
#SBATCH --job-name=equizipit-matching
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
root=${1:?Provide RUN_ROOT from the specialist training job}
shift
source jobs/_environment.sh
if (( $# == 0 )); then
    set -- --index "${SLURM_ARRAY_TASK_ID:?Specify --index or submit a Slurm array}"
fi
exec "$PYTHON" -m evaluation.paper matching "$root" "$@"

#!/usr/bin/env bash
#SBATCH --job-name=equi-unfitted
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
if [[ "${UNFITTED_STAGE:?}" == summary ]]; then
 python -m experiments.mnist.unfitted_check --launch "${UNFITTED_LAUNCH:?}" --summary
 python scripts/plot_capacity_3d.py --ablation "${UNFITTED_LAUNCH}" --output "${UNFITTED_LAUNCH}/summary/figures"
else
 python -m experiments.mnist.unfitted_check --launch "${UNFITTED_LAUNCH:?}" --index "${SLURM_ARRAY_TASK_ID:?}"
fi

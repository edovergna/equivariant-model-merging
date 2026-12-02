#!/usr/bin/env bash
#SBATCH --job-name=pathmnist-standing
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --array=0-1
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
groups=(C4 D4)
python -m experiments.pathmnist_standing --group "${groups[${SLURM_ARRAY_TASK_ID:?}]}" \
    --source "${PATH_BASE:?}" --output "${PATH_STANDING:?}"

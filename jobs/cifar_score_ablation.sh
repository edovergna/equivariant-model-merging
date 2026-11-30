#!/usr/bin/env bash
#SBATCH --job-name=score-ablation
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-9%5
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cohorts=(C4 D4)
index=${SLURM_ARRAY_TASK_ID:?}
python -m experiments.cifar_score_ablation --output "${SCORE_ABLATION_OUTPUT:?}" \
    --cohort "${cohorts[index / 5]}" --pair "$((index % 5))"

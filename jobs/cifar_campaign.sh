#!/usr/bin/env bash
#SBATCH --job-name=paper-cifar
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
cd "${CAMPAIGN_CODE:?}"
python -m experiments.cifar_campaign "${CAMPAIGN_STAGE:?}" --root "${CAMPAIGN_ROOT:?}" --index "${SLURM_ARRAY_TASK_ID:-0}"

#!/usr/bin/env bash
#SBATCH --job-name=ordinary-merge
#SBATCH --partition=gpu_a100
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
EXTRA=()
if [[ "${RESNET_STAGE:?}" == check ]]; then EXTRA+=(--check); fi
python -m experiments.planar.ordinary_merging --launch "${RESNET_LAUNCH:?}" --pair "${SLURM_ARRAY_TASK_ID:-0}" "${EXTRA[@]}"

#!/usr/bin/env bash
#SBATCH --job-name=modelnet40
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --array=0-1
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -m experiments.modelnet40.run train --config "${MODELNET40_CONFIG:-configs/modelnet40/pilot.json}" \
    --out "${MODELNET40_OUT:?}" --source "${SLURM_ARRAY_TASK_ID:?}" --device cuda

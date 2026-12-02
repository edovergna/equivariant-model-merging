#!/usr/bin/env bash
#SBATCH --job-name=target-width
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
if [[ "${TARGET_STAGE:?}" == summary ]]; then
 python scripts/summarize_target_width.py --launch "${TARGET_LAUNCH:?}"
elif [[ "${TARGET_STAGE}" == check ]]; then
 python -m experiments.planar.target_width --launch "${TARGET_LAUNCH:?}" --check
else
 INDEX="${SLURM_ARRAY_TASK_ID:?}"
 if (( INDEX<0 || INDEX>3 )); then exit 2; fi
 python -m experiments.planar.target_width --launch "${TARGET_LAUNCH:?}" --pair "$((INDEX/2))" --scale "$((INDEX%2+1))"
fi

#!/usr/bin/env bash
#SBATCH --job-name=equi-fit-ablation
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-18%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
MANIFEST="${FIT_MANIFEST:?Set the frozen study manifest}"
STAGE="${FIT_STAGE:?Set check, run or summary}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"
if [[ "${STAGE}" == summary ]]; then
    python -m experiments.mnist.fit_ablation summary --manifest "${MANIFEST}"
elif [[ "${STAGE}" == check ]]; then
    python -m experiments.mnist.fit_ablation run --manifest "${MANIFEST}" --index "${INDEX}" \
        --device cuda --check-only --output-dir "${MANIFEST%/*}/checks/pair_${INDEX}"
elif [[ "${STAGE}" == run ]]; then
    python -m experiments.mnist.fit_ablation run --manifest "${MANIFEST}" --index "${INDEX}" --device cuda
else
    echo "Unknown FIT_STAGE: ${STAGE}" >&2; exit 2
fi

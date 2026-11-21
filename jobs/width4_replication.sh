#!/usr/bin/env bash
#SBATCH --job-name=equi-x4-merge
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
if [[ "${REPLICATION_STAGE:?}" == summary ]]; then
    python scripts/summarize_width4_replication.py --launch "${REPLICATION_LAUNCH:?}"
else
    PAIR="${SLURM_ARRAY_TASK_ID:?}"
    if (( PAIR<2 || PAIR>4 )); then exit 2; fi
    python -m experiments.mnist.residual_merging variant-merge \
        --config "${REPLICATION_LAUNCH:?}/config.json" \
        --source-dir results/stage3/residual_cifar10_c4_wide4_extra/sources \
        --replicate "${PAIR}" --device cuda \
        --output-dir "${REPLICATION_LAUNCH}/merges/seed_${PAIR}"
fi

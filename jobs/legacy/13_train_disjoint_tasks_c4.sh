#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-tasktrain
#SBATCH --partition=gpu_a100
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-3%4
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as an array}"

case "${TASK_ID}" in
    0) FAMILY=eq;  TASK=a ;;
    1) FAMILY=eq;  TASK=b ;;
    2) FAMILY=cnn; TASK=a ;;
    3) FAMILY=cnn; TASK=b ;;
    *) echo "Unexpected array task ${TASK_ID}" >&2; exit 2 ;;
esac

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/equi-mm-matplotlib-${SLURM_ARRAY_JOB_ID}-${TASK_ID}"

python main.py train-disjoint-tasks \
    --config configs/mnist/disjoint_tasks_c4.json \
    --output-dir results/mnist/disjoint_tasks_c4 \
    --family "${FAMILY}" \
    --task "${TASK}" \
    --seeds 0 1 2 3 4 \
    --data-root data \
    --device cuda

for seed in 0 1 2 3 4; do
    test -f "results/mnist/disjoint_tasks_c4/endpoints/${FAMILY}/task_${TASK}/seed_${seed}/complete.json"
done
echo "completed family=${FAMILY} task=${TASK}"

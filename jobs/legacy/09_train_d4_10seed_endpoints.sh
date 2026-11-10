#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-d4-10seed
#SBATCH --partition=gpu_a100
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-3%4
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array}"
BASE_OUTPUT="results/mnist/d4_validation_5epoch"
BRANCH_OUTPUT="results/mnist/d4_branches_10seeds_branch0"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "Missing environment at ${ENV_DIR}; submit jobs/00_setup_environment.sh first" >&2
    exit 2
fi
for family in eq cnn; do
    if [[ ! -f "${REPO_DIR}/${BASE_OUTPUT}/seed_0/${family}/complete.json" \
          || ! -f "${REPO_DIR}/${BRANCH_OUTPUT}/seed_0/${family}/branch_0/complete.json" ]]; then
        echo "Missing completed D4 pilot endpoint for ${family}" >&2
        exit 2
    fi
done

case "${TASK_ID}" in
    0) FAMILY=eq;  SEEDS=(1 2 3 4 5) ;;
    1) FAMILY=eq;  SEEDS=(6 7 8 9) ;;
    2) FAMILY=cnn; SEEDS=(1 2 3 4 5) ;;
    3) FAMILY=cnn; SEEDS=(6 7 8 9) ;;
    *) echo "Unexpected array task ${TASK_ID}" >&2; exit 2 ;;
esac

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"

cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/equi-mm-matplotlib-${SLURM_ARRAY_JOB_ID}-${TASK_ID}"

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this allocation")
print(f"torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}")
PY

echo "D4 array task=${TASK_ID} family=${FAMILY} seeds=${SEEDS[*]}"
python main.py train \
    --config configs/mnist/validation.json \
    --output-dir "${BASE_OUTPUT}" \
    --group D4 \
    --models "${FAMILY}" \
    --seeds "${SEEDS[@]}" \
    --epochs 5 \
    --skip-plot \
    --data-root data \
    --device cuda

python main.py branch \
    --source-dir "${BASE_OUTPUT}" \
    --output-dir "${BRANCH_OUTPUT}" \
    --models "${FAMILY}" \
    --seeds "${SEEDS[@]}" \
    --branches 1 \
    --epochs 2 \
    --checkpoint last.pt \
    --protocol-seeds 0 1 2 3 4 5 6 7 8 9 \
    --protocol-models eq cnn \
    --data-root data \
    --device cuda

for seed in "${SEEDS[@]}"; do
    test -f "${BASE_OUTPUT}/seed_${seed}/${FAMILY}/complete.json"
    test -f "${BRANCH_OUTPUT}/seed_${seed}/${FAMILY}/branch_0/complete.json"
    test -f "${BRANCH_OUTPUT}/seed_${seed}/${FAMILY}/branch_0/last.pt"
done
echo "completed D4 array task=${TASK_ID} family=${FAMILY} seeds=${SEEDS[*]}"

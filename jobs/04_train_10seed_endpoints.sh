#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-10seed
#SBATCH --partition=gpu_a100
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --array=0-3%4
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array}"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "Missing environment at ${ENV_DIR}; submit jobs/00_setup_environment.sh first" >&2
    exit 2
fi
if [[ ! -f "${REPO_DIR}/results/mnist/validation_5epoch/protocol.json" ]]; then
    echo "Missing results/mnist/validation_5epoch; copy the existing seed 0--2 artifacts first" >&2
    exit 2
fi

case "${TASK_ID}" in
    0) FAMILY=eq;  SEEDS=(0 1 2 3 4) ;;
    1) FAMILY=eq;  SEEDS=(5 6 7 8 9) ;;
    2) FAMILY=cnn; SEEDS=(0 1 2 3 4) ;;
    3) FAMILY=cnn; SEEDS=(5 6 7 8 9) ;;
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

echo "array task=${TASK_ID} family=${FAMILY} seeds=${SEEDS[*]}"

# Existing completed runs are retained. Missing seeds are trained with the same
# five-epoch protocol as the original independent endpoints.
python main.py train \
    --config configs/mnist/validation.json \
    --output-dir results/mnist/validation_5epoch \
    --models "${FAMILY}" \
    --seeds "${SEEDS[@]}" \
    --epochs 5 \
    --skip-plot \
    --data-root data \
    --device cuda

# ZipIt needs only branch_0. This reproduces its original two-epoch continuation
# with a fresh Adam optimizer without training three unused sibling branches.
python main.py branch \
    --source-dir results/mnist/validation_5epoch \
    --output-dir results/mnist/branches_10seeds_branch0 \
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
    test -f "results/mnist/branches_10seeds_branch0/seed_${seed}/${FAMILY}/branch_0/complete.json"
done
echo "completed array task=${TASK_ID} family=${FAMILY} seeds=${SEEDS[*]}"

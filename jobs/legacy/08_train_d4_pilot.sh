#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-d4pilot
#SBATCH --partition=gpu_a100
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=jobs/slurm-%x-%j.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
BASE_OUTPUT="results/mnist/d4_validation_5epoch"
BRANCH_OUTPUT="results/mnist/d4_branches_10seeds_branch0"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "Missing environment at ${ENV_DIR}; submit jobs/00_setup_environment.sh first" >&2
    exit 2
fi
if [[ ! -d "${REPO_DIR}/data/MNIST/raw" ]]; then
    echo "Missing MNIST data under ${REPO_DIR}/data; run main.py download first" >&2
    exit 2
fi

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"

cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/equi-mm-matplotlib-${SLURM_JOB_ID}"

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this allocation")
print(f"torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}")
PY

echo "D4 pilot: full-width EQ and CNN, seed 0, five base epochs"
python main.py train \
    --config configs/mnist/validation.json \
    --output-dir "${BASE_OUTPUT}" \
    --group D4 \
    --models eq cnn \
    --seeds 0 \
    --epochs 5 \
    --skip-plot \
    --data-root data \
    --device cuda

echo "D4 pilot: two-epoch branch_0 continuation"
python main.py branch \
    --source-dir "${BASE_OUTPUT}" \
    --output-dir "${BRANCH_OUTPUT}" \
    --models eq cnn \
    --seeds 0 \
    --branches 1 \
    --epochs 2 \
    --checkpoint last.pt \
    --protocol-seeds 0 1 2 3 4 5 6 7 8 9 \
    --protocol-models eq cnn \
    --data-root data \
    --device cuda

for family in eq cnn; do
    test -f "${BASE_OUTPUT}/seed_0/${family}/complete.json"
    test -f "${BRANCH_OUTPUT}/seed_0/${family}/branch_0/complete.json"
    test -f "${BRANCH_OUTPUT}/seed_0/${family}/branch_0/last.pt"
done

echo "D4 pilot completed successfully"

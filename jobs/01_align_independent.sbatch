#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-align
#SBATCH --partition=gpu_a100
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=jobs/slurm-%x-%j.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "Missing environment at ${ENV_DIR}; submit jobs/00_setup_environment.sbatch first" >&2
    exit 2
fi
if [[ ! -f "${REPO_DIR}/results/mnist/branches_2epoch/protocol.json" ]]; then
    echo "Missing results/mnist/branches_2epoch; copy the ignored branch artifacts to Snellius first" >&2
    exit 2
fi
if [[ ! -f "${REPO_DIR}/results/mnist/interpolations_independent_branch0/complete.json" ]]; then
    echo "Missing completed raw independent interpolation results needed for comparison" >&2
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

python main.py align-independent \
    --source-dir results/mnist/branches_2epoch \
    --raw-output-dir results/mnist/interpolations_independent_branch0 \
    --output-dir results/mnist/interpolations_aligned_branch0 \
    --seeds 0 1 2 \
    --models eq cnn \
    --branch 0 \
    --steps 11 \
    --data-root data \
    --device cuda

#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-zip10
#SBATCH --partition=gpu_a100
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=jobs/slurm-%x-%j.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
SOURCE="${REPO_DIR}/results/mnist/branches_10seeds_branch0"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "Missing environment at ${ENV_DIR}; submit jobs/00_setup_environment.sh first" >&2
    exit 2
fi
for seed in {0..9}; do
    for family in eq cnn; do
        endpoint="${SOURCE}/seed_${seed}/${family}/branch_0"
        if [[ ! -f "${endpoint}/complete.json" || ! -f "${endpoint}/last.pt" ]]; then
            echo "Missing endpoint ${endpoint}" >&2
            exit 2
        fi
    done
done

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"

cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/equi-mm-matplotlib-${SLURM_JOB_ID}"

python main.py zip-independent \
    --source-dir results/mnist/branches_10seeds_branch0 \
    --output-dir results/mnist/zipit_10seeds_disjoint_branch0 \
    --seeds 0 1 2 3 4 5 6 7 8 9 \
    --models eq cnn \
    --branch 0 \
    --pairing disjoint \
    --calibration-examples 1024 \
    --recalibration-examples 4096 \
    --samples-per-batch 4096 \
    --alpha 0.3 \
    --beta 0.125 \
    --data-root data \
    --device cuda

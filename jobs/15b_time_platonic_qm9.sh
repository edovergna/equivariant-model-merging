#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-qm9-time
#SBATCH --partition=gpu_a100
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ENV_DIR="${PLATONIC_QM9_ENV:-${REPO_DIR}/.deps/platonic-qm9-env}"
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python scripts/setup_platonic_qm9.py
test -d data/qm9/processed
python experiments/qm9/benchmark_training.py \
    --config configs/qm9/pilot.yaml \
    --output-dir "results/qm9/timing/job_${SLURM_JOB_ID}"

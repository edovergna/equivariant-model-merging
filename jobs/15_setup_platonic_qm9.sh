#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-qm9-setup
#SBATCH --partition=rome
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ENV_DIR="${PLATONIC_QM9_ENV:-${REPO_DIR}/.deps/platonic-qm9-env}"
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
cd "${REPO_DIR}"
python -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
python -m pip install -r experiments/qm9/requirements.txt
python scripts/setup_platonic_qm9.py
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python experiments/qm9/run.py check training
python -c 'from torch_geometric.datasets import QM9; QM9(root="data/qm9")'
python .deps/PlatonicTransformers/meta_main.py qm9_regr \
    --config configs/qm9/smoke.yaml \
    --system.output_dir "results/qm9/setup_smoke/job_${SLURM_JOB_ID}"

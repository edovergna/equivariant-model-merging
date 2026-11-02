#!/usr/bin/env bash
#SBATCH --job-name=equi-stage1
#SBATCH --partition=rome
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=jobs/slurm-%x-%j.out

set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
if [[ ! -x "${ENV_DIR}/bin/python" || ! -f "${REPO_DIR}/experiments/mnist/study.py" ]]; then
    echo "Missing planar environment or study.py; see jobs/README.md" >&2
    exit 2
fi
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python -m unittest discover -s tests -p 'test_study.py' -v
python -m experiments.mnist.study run \
    --config configs/mnist/stage1_smoke.json \
    --output-dir "${STAGE1_OUTPUT:-results/stage1/job_${SLURM_JOB_ID}}" \
    --data-root data --device cpu --download

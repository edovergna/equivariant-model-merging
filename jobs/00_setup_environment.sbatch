#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-setup
#SBATCH --partition=cbuild
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=jobs/slurm-%x-%j.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"

if [[ ! -f "${REPO_DIR}/main.py" ]]; then
    echo "main.py not found in SLURM_SUBMIT_DIR=${REPO_DIR}; run sbatch from the repository root" >&2
    exit 2
fi

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0

python -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    'torch>=2.2,<3' 'torchvision>=0.17,<1'

cd "${REPO_DIR}"
python scripts/setup_environment.py
python main.py download
python -m unittest discover -s tests -v

echo "Environment ready at ${ENV_DIR}"

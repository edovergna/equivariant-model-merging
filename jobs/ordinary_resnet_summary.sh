#!/usr/bin/env bash
#SBATCH --job-name=ordinary-summary
#SBATCH --partition=rome
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
python scripts/summarize_ordinary_merges.py --launch "${RESNET_LAUNCH:?}"

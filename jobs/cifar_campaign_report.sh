#!/usr/bin/env bash
#SBATCH --job-name=paper-cifar-report
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
python "${CAMPAIGN_ROOT:?}/summarize_cifar_campaign.py" --root "$CAMPAIGN_ROOT"

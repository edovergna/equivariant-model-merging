#!/usr/bin/env bash
#SBATCH --job-name=equizipit-symmetry
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
root=${1:?Provide RUN_ROOT from the main job}
source jobs/_environment.sh
exec "$PYTHON" -m evaluation.paper symmetry "$root" --summary

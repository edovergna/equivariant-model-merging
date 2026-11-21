#!/usr/bin/env bash
#SBATCH --job-name=ordinary-resnet-check
#SBATCH --partition=gpu_a100
#SBATCH --time=00:20:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
python -m experiments.mnist.ordinary_resnet \
  --config "${RESNET_LAUNCH:?}/config.json" \
  --output-dir "${RESNET_LAUNCH}/preflight"

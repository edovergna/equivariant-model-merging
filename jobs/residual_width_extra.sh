#!/usr/bin/env bash
#SBATCH --job-name=equi-x4-extra
#SBATCH --partition=gpu_a100
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-5%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
INDEX="${SLURM_ARRAY_TASK_ID:?}"
if (( INDEX<0 || INDEX>5 )); then exit 2; fi
REPLICATE=$(( INDEX/2+2 ))
if (( INDEX%2==0 )); then TASK=a; else TASK=b; fi
python -m experiments.planar.residual train --config "${WIDTH_EXTRA_LAUNCH:?}/config.json" \
 --data-root data --output-dir results/stage3/residual_cifar10_c4_wide4_extra/sources \
 --device cuda --task "${TASK}" --replicates "${REPLICATE}"

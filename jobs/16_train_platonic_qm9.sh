#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-qm9
#SBATCH --partition=gpu_a100
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-1%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ENV_DIR="${PLATONIC_QM9_ENV:-${REPO_DIR}/.deps/platonic-qm9-env}"
SEED="${SLURM_ARRAY_TASK_ID:?Submit as an array}"
TASK_TARGET="${QM9_TARGET:-alpha}"
case "${TASK_TARGET}" in
    mu|alpha|homo|lumo|gap|r2|zpve|U0|U|H|G|Cv|U0_atom|U_atom|H_atom|G_atom|A|B|C) ;;
    *) printf 'Unsupported QM9 target: %s\n' "${TASK_TARGET}" >&2; exit 1 ;;
esac
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python scripts/setup_platonic_qm9.py
python .deps/PlatonicTransformers/meta_main.py qm9_regr \
    --config configs/qm9/pilot.yaml \
    --seed "${SEED}" \
    --dataset.target "${TASK_TARGET}" \
    --system.output_dir "results/qm9/${TASK_TARGET}_pilot/seed_${SEED}"

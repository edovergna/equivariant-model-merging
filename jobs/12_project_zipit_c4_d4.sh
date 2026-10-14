#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-project-zip
#SBATCH --partition=gpu_a100
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-1
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "Missing environment at ${ENV_DIR}" >&2
    exit 2
fi

sources=(
    "results/mnist/zipit_eq_10seeds_disjoint_branch0"
    "results/mnist/d4_zipit_eq_10seeds_disjoint_branch0"
)
outputs=(
    "results/mnist/zipit_eq_projected_10seeds_disjoint_branch0"
    "results/mnist/d4_zipit_eq_projected_10seeds_disjoint_branch0"
)

source_dir="${sources[${SLURM_ARRAY_TASK_ID}]}"
output_dir="${outputs[${SLURM_ARRAY_TASK_ID}]}"

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"

cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/equi-mm-matplotlib-${SLURM_JOB_ID}"

python main.py project-eq-zipit \
    --source-dir "${source_dir}" \
    --output-dir "${output_dir}" \
    --recalibration-examples 4096 \
    --data-root data \
    --device cuda

test -f "${output_dir}/complete.json"
echo "completed projected unconstrained ZipIt: ${output_dir}"

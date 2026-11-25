#!/usr/bin/env bash
#SBATCH --job-name=c4-test
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
cd "${TEST_CAMPAIGN:?}/merge_code"
if [[ "${TEST_STAGE:-evaluate}" == prepare ]]; then
 python "${TEST_OUTPUT:?}/evaluate.py" --campaign "$TEST_CAMPAIGN" --output "$TEST_OUTPUT" --prepare
elif [[ "${TEST_STAGE:-evaluate}" == summary ]]; then
 python "${TEST_OUTPUT:?}/evaluate.py" --campaign "$TEST_CAMPAIGN" --output "$TEST_OUTPUT" --summary
else
 python "${TEST_OUTPUT:?}/evaluate.py" --campaign "$TEST_CAMPAIGN" --output "$TEST_OUTPUT" --pair "${SLURM_ARRAY_TASK_ID:?}"
fi

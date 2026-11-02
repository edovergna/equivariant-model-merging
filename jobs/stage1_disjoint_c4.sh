#!/usr/bin/env bash
#SBATCH --job-name=equi-task-c4
#SBATCH --partition=gpu_a100
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-1%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
STUDY_ROOT="${STAGE1_TASK_ROOT:-results/stage1/disjoint_c4}"
STUDY_STAGE="${TASK_STUDY_STAGE:-train}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS=4
python -m unittest discover -s tests -p 'test_task_study.py' -v
if [[ "${STUDY_STAGE}" == train ]]; then
    case "${SLURM_ARRAY_TASK_ID:?}" in
        0) TASK=a ;;
        1) TASK=b ;;
        *) echo "Unexpected source array index" >&2; exit 2 ;;
    esac
    python -m experiments.mnist.task_study train \
        --config configs/mnist/stage1_disjoint_c4.json \
        --task "${TASK}" --source-dir "${STUDY_ROOT}/sources" --device cuda
elif [[ "${STUDY_STAGE}" == merge ]]; then
    python -m experiments.mnist.task_study merge \
        --config configs/mnist/stage1_disjoint_c4.json \
        --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/merging" --device cuda
else
    echo "Unknown TASK_STUDY_STAGE=${STUDY_STAGE}" >&2
    exit 2
fi

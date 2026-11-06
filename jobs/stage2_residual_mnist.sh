#!/usr/bin/env bash
#SBATCH --job-name=equi-residual-mnist
#SBATCH --partition=gpu_a100
#SBATCH --time=00:20:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-1%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail
# This file never submits follow-up jobs.
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from repository root}"
STAGE="${RESIDUAL_STAGE:-check}"
case "${STAGE}" in check|time|train-pilot|train|check-merge|merge|check-location|merge-location|check-regular|merge-regular|merge-pairs|check-depth|merge-depth|check-full|merge-full) ;; *) echo "Unknown residual stage: ${STAGE}" >&2; exit 2 ;; esac
INDEX="${SLURM_ARRAY_TASK_ID:?}"
TASK_ARGS=()
if [[ "${STAGE}" == train-pilot ]]; then
    if (( INDEX<0 || INDEX>3 )); then echo "Pilot requires indices 0..3" >&2; exit 2; fi
    DATASET_INDEX=$(( INDEX/2 ))
    if (( INDEX%2==0 )); then TASK=a; else TASK=b; fi
    TASK_ARGS=(--task "${TASK}")
elif [[ "${STAGE}" == train ]]; then
    if (( INDEX<0 || INDEX>19 )); then echo "Full training requires indices 0..19" >&2; exit 2; fi
    DATASET_INDEX=$(( INDEX/10 ))
    REPLICATE=$(( (INDEX%10)/2 ))
    if (( INDEX%2==0 )); then TASK=a; else TASK=b; fi
    TASK_ARGS=(--task "${TASK}" --replicates "${REPLICATE}")
elif [[ "${STAGE}" == merge-pairs || "${STAGE}" == check-depth || "${STAGE}" == merge-depth || "${STAGE}" == check-full || "${STAGE}" == merge-full ]]; then
    if (( INDEX<0 || INDEX>9 )); then echo "Pair comparison requires indices 0..9" >&2; exit 2; fi
    DATASET_INDEX=$(( INDEX/5 ))
    REPLICATE=$(( INDEX%5 ))
else
    DATASET_INDEX="${INDEX}"
fi
case "${DATASET_INDEX}" in
    0) DATASET=mnist ;;
    1) DATASET=fashion_mnist ;;
    *) echo "Expected dataset index 0 or 1" >&2; exit 2 ;;
esac
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS=4
ROOT="${RESIDUAL_ROOT:-results/stage2/residual_${DATASET}_c4}"
if [[ "${STAGE}" == train* ]]; then
    OUTPUT="${ROOT}/sources"
elif [[ "${STAGE}" == merge-pairs || "${STAGE}" == check-depth || "${STAGE}" == merge-depth || "${STAGE}" == check-full || "${STAGE}" == merge-full ]]; then
    OUTPUT="${ROOT}/${STAGE}_${RESIDUAL_RUN_TAG:-${SLURM_JOB_ID}}/seed_${REPLICATE}"
else
    OUTPUT="${ROOT}/${STAGE}_${RESIDUAL_RUN_TAG:-${SLURM_JOB_ID}}"
fi
if [[ "${STAGE}" == check-full || "${STAGE}" == merge-full ]]; then
    python -m unittest discover -s tests -p 'test_residual*.py' -v
    if [[ "${STAGE}" == check-full ]]; then TASK_ARGS=(--check-only); fi
    python -m experiments.mnist.residual_merging full-study \
        --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
        --source-dir "${ROOT}/sources" --output-dir "${OUTPUT}" --device cuda \
        --reference-dir "${ROOT}/merge-depth_${RESIDUAL_REFERENCE_TAG:?Set the two-block depth reference tag}/seed_${REPLICATE}" \
        --replicate "${REPLICATE}" "${TASK_ARGS[@]}"
    exit
fi
if [[ "${STAGE}" == check-depth || "${STAGE}" == merge-depth ]]; then
    python -m unittest discover -s tests -p 'test_residual*.py' -v
    if (( REPLICATE==0 )); then
        REFERENCE="${ROOT}/merge-regular_20261105T155155Z"
    else
        REFERENCE="${ROOT}/merge-pairs_${RESIDUAL_REFERENCE_TAG:?Set frozen five-pair tag}/seed_${REPLICATE}/regular"
    fi
    if [[ "${STAGE}" == check-depth ]]; then TASK_ARGS=(--check-only); fi
    python -m experiments.mnist.residual_merging depth-study \
        --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
        --source-dir "${ROOT}/sources" --output-dir "${OUTPUT}" --device cuda \
        --reference-dir "${REFERENCE}" --replicate "${REPLICATE}" "${TASK_ARGS[@]}"
    exit
fi
if [[ "${STAGE}" == merge-pairs ]]; then
    python -m unittest discover -s tests -p 'test_residual*.py' -v
    python -m experiments.mnist.residual_merging pair-study \
        --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
        --source-dir "${ROOT}/sources" --output-dir "${OUTPUT}" --device cuda \
        --replicate "${REPLICATE}"
    exit
fi
if [[ "${STAGE}" == check-regular || "${STAGE}" == merge-regular ]]; then
    python -m unittest discover -s tests -p 'test_residual*.py' -v
    if [[ "${STAGE}" == check-regular ]]; then TASK_ARGS=(--check-only); fi
    python -m experiments.mnist.residual_merging compare-representations \
        --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
        --source-dir "${ROOT}/sources" --output-dir "${OUTPUT}" --device cuda \
        --reference-dir "${ROOT}/merge-location_${RESIDUAL_REFERENCE_TAG:?Set the frozen location reference tag}" \
        "${TASK_ARGS[@]}"
    exit
fi
if [[ "${STAGE}" == check-location || "${STAGE}" == merge-location ]]; then
    python -m unittest discover -s tests -p 'test_residual*.py' -v
    if [[ "${STAGE}" == check-location ]]; then TASK_ARGS=(--check-only); fi
    python -m experiments.mnist.residual_merging compare-locations \
        --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
        --source-dir "${ROOT}/sources" --output-dir "${OUTPUT}" --device cuda \
        --reference-dir "${ROOT}/merge_${RESIDUAL_REFERENCE_TAG:?Set the frozen reference run tag}" \
        "${TASK_ARGS[@]}"
    exit
fi
if [[ "${STAGE}" == check-merge || "${STAGE}" == merge ]]; then
    python -m unittest discover -s tests -p 'test_residual*.py' -v
    COMMAND=merge
    if [[ "${STAGE}" == check-merge ]]; then COMMAND=check; fi
    python -m experiments.mnist.residual_merging "${COMMAND}" \
        --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
        --source-dir "${ROOT}/sources" --output-dir "${OUTPUT}" --device cuda
    exit
fi
python -m unittest discover -s tests -p test_residual.py -v
python -m experiments.mnist.residual "${STAGE}" \
    --config "configs/mnist/stage2_residual_${DATASET}_c4.json" \
    --output-dir "${OUTPUT}" --device cuda "${TASK_ARGS[@]}"

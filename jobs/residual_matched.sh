#!/usr/bin/env bash
#SBATCH --job-name=equi-residual-matched
#SBATCH --partition=gpu_a100
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-11%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail
# Frozen existing cohorts: MNIST/Fashion pairs 0..4, CIFAR pairs 0..1.
# This dispatcher never submits follow-up jobs or trains source checkpoints.
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
STAGE="${MATCHED_STAGE:?Set a matched, depth or variant stage}"
TAG="${MATCHED_RUN_TAG:?Set one persistent cohort tag}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4

if [[ "${STAGE}" == variant-summary ]]; then
    if (( INDEX!=0 )); then echo "Variant summary requires index zero" >&2; exit 2; fi
    for VARIANT in clip_text wide2; do
        RESULT_BASE="results/stage3/residual_cifar10_c4_${VARIANT}"
        python -m experiments.mnist.residual_merging matched-depth-summary \
            --config "configs/cifar10/stage3_residual_c4_${VARIANT}.json" \
            --source-dir "${RESULT_BASE}/sources" --replicates 0 1 \
            --input-dirs "${RESULT_BASE}/variant-merges_${TAG}/seed_0" "${RESULT_BASE}/variant-merges_${TAG}/seed_1" \
            --output-dir "results/cifar10_source_variant_merges_launch_${TAG}/summary/${VARIANT}"
    done
    exit
fi
if [[ "${STAGE}" == variant-check || "${STAGE}" == variant-study ]]; then
    if (( INDEX<0 || INDEX>3 )); then echo "Variant merges require indices 0..3" >&2; exit 2; fi
    if (( INDEX<2 )); then VARIANT=clip_text; else VARIANT=wide2; fi
    REPLICATE=$(( INDEX%2 ))
    RESULT_BASE="results/stage3/residual_cifar10_c4_${VARIANT}"
    EXTRA=()
    FAMILY=variant-merges
    if [[ "${STAGE}" == variant-check ]]; then
        FAMILY=check-variant-merges
        EXTRA+=(--check-only)
    fi
    python -m experiments.mnist.residual_merging variant-merge \
        --config "configs/cifar10/stage3_residual_c4_${VARIANT}.json" \
        --source-dir "${RESULT_BASE}/sources" --replicate "${REPLICATE}" --device cuda \
        --output-dir "${RESULT_BASE}/${FAMILY}_${TAG}/seed_${REPLICATE}" "${EXTRA[@]}"
    exit
fi

if [[ "${STAGE}" == summary || "${STAGE}" == depth-summary ]]; then
    if (( INDEX != 0 )); then echo "Summary requires index zero" >&2; exit 2; fi
    for DATASET in mnist fashion_mnist cifar10; do
        REPLICATES=(0 1 2 3 4)
        CONFIG="configs/mnist/stage2_residual_${DATASET}_c4.json"
        RESULT_BASE="results/stage2/residual_${DATASET}_c4"
        if [[ "${DATASET}" == cifar10 ]]; then
            REPLICATES=(0 1)
            CONFIG=configs/cifar10/stage3_residual_c4.json
            RESULT_BASE=results/stage3/residual_cifar10_c4
        fi
        INPUTS=()
        FAMILY=matched
        COMMAND=matched-summary
        LAUNCH_FAMILY=matched_residual_launch
        if [[ "${STAGE}" == depth-summary ]]; then
            FAMILY=matched-depth
            COMMAND=matched-depth-summary
            LAUNCH_FAMILY=matched_residual_depth_launch
        fi
        for REPLICATE in "${REPLICATES[@]}"; do
            INPUTS+=("${RESULT_BASE}/${FAMILY}_${TAG}/seed_${REPLICATE}")
        done
        python -m experiments.mnist.residual_merging "${COMMAND}" \
            --config "${CONFIG}" --source-dir "${RESULT_BASE}/sources" \
            --output-dir "results/${LAUNCH_FAMILY}_${TAG}/summary/${DATASET}" \
            --replicates "${REPLICATES[@]}" --input-dirs "${INPUTS[@]}"
    done
    exit
fi
if [[ "${STAGE}" != check && "${STAGE}" != study && "${STAGE}" != depth-check && "${STAGE}" != depth ]]; then
    echo "Unknown MATCHED_STAGE: ${STAGE}" >&2; exit 2
fi
if (( INDEX < 0 || INDEX > 11 )); then echo "Expected indices 0..11" >&2; exit 2; fi
if (( INDEX < 5 )); then
    DATASET=mnist; REPLICATE="${INDEX}"
elif (( INDEX < 10 )); then
    DATASET=fashion_mnist; REPLICATE=$(( INDEX-5 ))
else
    DATASET=cifar10; REPLICATE=$(( INDEX-10 ))
fi
CONFIG="configs/mnist/stage2_residual_${DATASET}_c4.json"
RESULT_BASE="results/stage2/residual_${DATASET}_c4"
if [[ "${DATASET}" == cifar10 ]]; then
    CONFIG=configs/cifar10/stage3_residual_c4.json
    RESULT_BASE=results/stage3/residual_cifar10_c4
fi
EXTRA=()
FAMILY=matched
COMMAND=matched
if [[ "${STAGE}" == check ]]; then
    EXTRA+=(--check-only)
    FAMILY=check-matched
fi
if [[ "${STAGE}" == depth-check || "${STAGE}" == depth ]]; then
    COMMAND=matched-depth
    FAMILY=matched-depth
    EXTRA+=(--reference-dir "${RESULT_BASE}/matched_${MATCHED_REFERENCE_TAG:?Set completed matched study tag}/seed_${REPLICATE}")
    if [[ "${STAGE}" == depth-check ]]; then
        FAMILY=check-matched-depth
        EXTRA+=(--check-only)
    fi
fi
python -m experiments.mnist.residual_merging "${COMMAND}" \
    --config "${CONFIG}" --source-dir "${RESULT_BASE}/sources" \
    --output-dir "${RESULT_BASE}/${FAMILY}_${TAG}/seed_${REPLICATE}" \
    --device cuda --replicate "${REPLICATE}" "${EXTRA[@]}"

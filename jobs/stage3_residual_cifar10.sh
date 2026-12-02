#!/usr/bin/env bash
#SBATCH --job-name=equi-residual-cifar10
#SBATCH --partition=gpu_a100
#SBATCH --time=00:20:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail
# Prepare/check/time/pilot first. This script never submits follow-up jobs.
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from repository root}"
STAGE="${CIFAR_STAGE:-check}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS=4
CONFIG=configs/cifar10/stage3_residual_c4.json
RESULT_ROOT="${CIFAR_ROOT:-results/stage3/residual_cifar10_c4}"
DATA_ROOT="${CIFAR_DATA_ROOT:-data}"
TAG="${CIFAR_RUN_TAG:-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}}"
# Additional source cohorts: gate/time indices 0=CLIP targets, 1=width x2;
# training indices 0..3=CLIP A0/B0/A1/B1, 4..7=wide A0/B0/A1/B1.
if [[ "${STAGE}" == variant-check || "${STAGE}" == variant-time || "${STAGE}" == variant-train ]]; then
    if [[ "${STAGE}" == variant-train ]]; then
        if (( INDEX<0 || INDEX>7 )); then echo "Variants train requires indices 0..7" >&2; exit 2; fi
        VARIANT=$(( INDEX/4 ))
        INDEX=$(( INDEX%4 ))
        STAGE=train
    else
        if (( INDEX<0 || INDEX>1 )); then echo "Variants check/time requires indices 0..1" >&2; exit 2; fi
        VARIANT="${INDEX}"
        INDEX=0
        STAGE="${STAGE#variant-}"
    fi
    if (( VARIANT==0 )); then SUFFIX=clip_text; else SUFFIX=wide2; fi
    CONFIG="configs/cifar10/stage3_residual_c4_${SUFFIX}.json"
    RESULT_ROOT="results/stage3/residual_cifar10_c4_${SUFFIX}"
fi
case "${STAGE}" in
    prepare|check|time)
        if (( INDEX != 0 )); then echo "${STAGE} requires index 0" >&2; exit 2; fi
        DEVICE=cuda
        if [[ "${STAGE}" == prepare ]]; then DEVICE=cpu; fi
        python -m experiments.planar.residual "${STAGE}" --config "${CONFIG}" \
            --data-root "${DATA_ROOT}" --output-dir "${RESULT_ROOT}/${STAGE}_${TAG}" --device "${DEVICE}"
        if [[ "${STAGE}" == time && "${CIFAR_STAGE:-}" == variant-time ]]; then
            # A timing failure cancels the dependent full array. This compares
            # a conservative estimate with its declared four-hour wall limit.
            python - "${RESULT_ROOT}/${STAGE}_${TAG}/timing.json" <<'PY'
import json, sys
rows=json.load(open(sys.argv[1]))['rows']
assert all(r['estimated_run_hours']*1.5 < 4 for r in rows), 'One-epoch estimate exceeds four-hour training limit'
PY
        fi
        ;;
    train-pilot|train)
        if [[ "${STAGE}" == train-pilot ]]; then MAX_INDEX=1; else MAX_INDEX=9; fi
        if (( INDEX < 0 || INDEX > MAX_INDEX )); then echo "Invalid training array index" >&2; exit 2; fi
        REPLICATE=$(( INDEX/2 ))
        if (( INDEX%2 == 0 )); then TASK=a; else TASK=b; fi
        python -m experiments.planar.residual train --config "${CONFIG}" \
            --data-root "${DATA_ROOT}" --output-dir "${RESULT_ROOT}/sources" --device cuda \
            --task "${TASK}" --replicates "${REPLICATE}"
        ;;
    check-merge|merge|test|check-localize|localize|check-normalization|normalization|check-downstream|downstream)
        if (( INDEX < 0 || INDEX > 4 )); then echo "Merge requires indices 0..4" >&2; exit 2; fi
        EXTRA=()
        if [[ "${STAGE}" == check-merge ]]; then EXTRA+=(--check-only); fi
        COMMAND=benchmark
        if [[ "${STAGE}" == check-localize || "${STAGE}" == localize ]]; then
            COMMAND=localize
            EXTRA+=(--reference-dir "${RESULT_ROOT}/merge_${CIFAR_REFERENCE_TAG:?Set the completed benchmark tag}/seed_${INDEX}")
            if [[ "${STAGE}" == check-localize ]]; then EXTRA+=(--check-only); fi
        fi
        if [[ "${STAGE}" == check-normalization || "${STAGE}" == normalization ]]; then
            COMMAND=normalization
            EXTRA+=(--reference-dir "${RESULT_ROOT}/localize_${CIFAR_REFERENCE_TAG:?Set the completed localization tag}/seed_${INDEX}")
            if [[ "${STAGE}" == check-normalization ]]; then EXTRA+=(--check-only); fi
        fi
        if [[ "${STAGE}" == check-downstream || "${STAGE}" == downstream ]]; then
            COMMAND=normalization
            EXTRA+=(--recalibrate-downstream --reference-dir "${RESULT_ROOT}/normalization_${CIFAR_REFERENCE_TAG:?Set the completed correction tag}/seed_${INDEX}")
            if [[ "${STAGE}" == check-downstream ]]; then EXTRA+=(--check-only); fi
        fi
        if [[ "${STAGE}" == test ]]; then
            EXTRA+=(--evaluation-split test --reference-dir "${RESULT_ROOT}/merge_${CIFAR_REFERENCE_TAG:?Set the completed validation run tag}/seed_${INDEX}")
        fi
        python -m experiments.planar.residual_merging "${COMMAND}" --config "${CONFIG}" \
            --source-dir "${RESULT_ROOT}/sources" --data-root "${DATA_ROOT}" \
            --output-dir "${RESULT_ROOT}/${STAGE}_${TAG}/seed_${INDEX}" --device cuda \
            --replicate "${INDEX}" "${EXTRA[@]}"
        ;;
    summarize|summarize-test)
        if (( INDEX != 0 )); then echo "Summary requires index 0" >&2; exit 2; fi
        FAMILY=merge
        if [[ "${STAGE}" == summarize-test ]]; then FAMILY=test; fi
        INPUTS=()
        for REPLICATE in 0 1 2 3 4; do
            INPUTS+=("${RESULT_ROOT}/${FAMILY}_${CIFAR_REFERENCE_TAG:?Set the completed benchmark run tag}/seed_${REPLICATE}")
        done
        python -m experiments.planar.residual_merging benchmark-summary --config "${CONFIG}" \
            --source-dir "${RESULT_ROOT}/sources" --output-dir "${RESULT_ROOT}/${STAGE}_${TAG}" \
            --input-dirs "${INPUTS[@]}"
        ;;
    *) echo "Unknown CIFAR_STAGE: ${STAGE}" >&2; exit 2 ;;
esac

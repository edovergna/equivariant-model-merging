#!/usr/bin/env bash
#SBATCH --job-name=equi-cifar-width
#SBATCH --partition=gpu_a100
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0
#SBATCH --output=jobs/slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
STAGE="${WIDTH_STAGE:?Set check, time, train, merge-check, merge or summary}"
TAG="${WIDTH_RUN_TAG:?Set the frozen study tag}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"
LAUNCH="results/cifar10_width_launch_${TAG}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4

if [[ "${STAGE}" == summary ]]; then
    if (( INDEX!=0 )); then echo "Summary requires index zero" >&2; exit 2; fi
    python -m experiments.planar.residual_merging width-summary \
        --study-manifest "${LAUNCH}/study.json" --output-dir "${LAUNCH}/summary"
    exit
fi
if [[ "${STAGE}" == check || "${STAGE}" == time ]]; then
    if (( INDEX!=0 )); then echo "New-width gates require index zero" >&2; exit 2; fi
    python -m experiments.planar.residual "${STAGE}" \
        --config "${LAUNCH}/configs/wide4.json" --data-root data \
        --output-dir "${LAUNCH}/${STAGE}" --device cuda
    if [[ "${STAGE}" == time ]]; then
        python - "${LAUNCH}/time/timing.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))['rows']
assert all(r['estimated_run_hours']*1.5 < 4 for r in rows), 'Buffered estimate exceeds four-hour source limit'
PY
    fi
    exit
fi
if [[ "${STAGE}" == train ]]; then
    if (( INDEX<0 || INDEX>9 )); then echo "Train requires indices 0..9" >&2; exit 2; fi
    if (( INDEX<6 )); then
        COHORT=wide2_extra; REPLICATE=$(( INDEX/2+2 ))
    else
        COHORT=wide4; REPLICATE=$(( (INDEX-6)/2 ))
    fi
    if (( INDEX%2==0 )); then TASK=a; else TASK=b; fi
    python -m experiments.planar.residual train --config "${LAUNCH}/configs/${COHORT}.json" \
        --data-root data --output-dir "results/stage3/residual_cifar10_c4_${COHORT}/sources" \
        --device cuda --task "${TASK}" --replicates "${REPLICATE}"
    exit
fi
if [[ "${STAGE}" == merge || "${STAGE}" == merge-check ]]; then
    if (( INDEX<0 || INDEX>4 )); then echo "Merge requires indices 0..4" >&2; exit 2; fi
    if (( INDEX<3 )); then
        COHORT=wide2_extra; REPLICATE=$(( INDEX+2 ))
    else
        COHORT=wide4; REPLICATE=$(( INDEX-3 ))
    fi
    FAMILY=width-merges; EXTRA=()
    if [[ "${STAGE}" == merge-check ]]; then FAMILY=check-width-merges; EXTRA+=(--check-only); fi
    python -m experiments.planar.residual_merging variant-merge \
        --config "${LAUNCH}/configs/${COHORT}.json" \
        --source-dir "results/stage3/residual_cifar10_c4_${COHORT}/sources" \
        --replicate "${REPLICATE}" --device cuda \
        --output-dir "results/stage3/residual_cifar10_c4_${COHORT}/${FAMILY}_${TAG}/seed_${REPLICATE}" \
        "${EXTRA[@]}"
    exit
fi
echo "Unknown WIDTH_STAGE: ${STAGE}" >&2
exit 2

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
STUDY_CONFIG="${TASK_STUDY_CONFIG:-configs/mnist/stage1_disjoint_c4_5pairs.json}"
WARD_ARGS=()
if [[ "${TASK_STUDY_SCALAR_WARD:-0}" == 1 ]]; then
    WARD_ARGS=(--ward-methods ward_scalar orbit_ward_regular orbit_ward_mixed)
fi
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS=4
python -m unittest discover -s tests -p 'test_task_study.py' -v
if [[ "${STUDY_STAGE}" == smoke-group ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    python -m experiments.mnist.task_study smoke \
        --config "${STUDY_CONFIG}" \
        --output-dir "${STUDY_ROOT}/preflight_${SLURM_JOB_ID}" --device cuda
elif [[ "${STUDY_STAGE}" == benchmark ]]; then
    python -m experiments.mnist.task_study benchmark \
        --config "${STUDY_CONFIG}" --study-root "${STUDY_ROOT}" \
        --output-dir "${STUDY_ROOT}/inference_cost/gpu_${SLURM_JOB_ID}" \
        --batch-sizes 1 64 --warmup 10 --iterations 50 --rounds 3 --device cuda
elif [[ "${STUDY_STAGE}" == fit-reconstruction ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    REPLICATE="${SLURM_ARRAY_TASK_ID:?}"
    python -m experiments.mnist.task_study diagnose \
        --config "${STUDY_CONFIG}" --replicates "${REPLICATE}" \
        --orbit-replication --orbit-depths 2 \
        --ward-methods orbit_ward_mixed orbit_fit_half orbit_fit_full \
        --orbit-reference "${STUDY_ROOT}/reconstruction/pair_${REPLICATE}" \
        --baseline-dir "${STUDY_ROOT}/merging/pair_${REPLICATE}" \
        --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/fitted_maps/pair_${REPLICATE}" --device cuda
elif [[ "${STUDY_STAGE}" == summarize-fitted ]]; then
    python -m experiments.mnist.task_study summarize-fitted \
        --config "${STUDY_CONFIG}" --study-root "${STUDY_ROOT}" \
        --input-dirs "${STUDY_ROOT}"/fitted_maps/pair_{0..14} \
        --output-dir "${STUDY_ROOT}/fitted_maps/summary"
elif [[ "${STUDY_STAGE}" == scalar-ward ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    REPLICATE="${SLURM_ARRAY_TASK_ID:?}"
    python -m experiments.mnist.task_study diagnose \
        --config "${STUDY_CONFIG}" --replicates "${REPLICATE}" \
        --orbit-replication --orbit-depths 2 4 6 --ward-methods ward_scalar \
        --baseline-dir "${STUDY_ROOT}/merging/pair_${REPLICATE}" \
        --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/scalar_ward/pair_${REPLICATE}" --device cuda
elif [[ "${STUDY_STAGE}" == summarize-control ]]; then
    python -m experiments.mnist.task_study summarize \
        --config "${STUDY_CONFIG}" --replicates 0 1 2 3 4 \
        --input-dirs "${STUDY_ROOT}"/merging/pair_{0..4} \
        --orbit-input-dirs "${STUDY_ROOT}"/reconstruction/pair_{0..4} \
        --scalar-input-dirs "${STUDY_ROOT}"/scalar_ward/pair_{0..4} \
        --output-dir "${STUDY_ROOT}/summary_control_5pairs"
elif [[ "${STUDY_STAGE}" == summarize-expanded ]]; then
    python -m experiments.mnist.task_study summarize \
        --config "${STUDY_CONFIG}" \
        --input-dirs "${STUDY_ROOT}"/merging/pair_{0..14} \
        --orbit-input-dirs "${STUDY_ROOT}"/reconstruction/pair_{0..14} \
        --scalar-input-dirs "${STUDY_ROOT}"/scalar_ward/pair_{0..4} \
        --confirmatory-replicates {5..14} \
        --output-dir "${STUDY_ROOT}/summary_15pairs"
elif [[ "${STUDY_STAGE}" == train-all-pairs ]]; then
    TASK_INDEX="${SLURM_ARRAY_TASK_ID:?}"
    if (( TASK_INDEX < 0 )); then
        echo "Expected nonnegative training array index" >&2; exit 2
    fi
    REPLICATE=$(( TASK_INDEX / 2 ))
    if (( TASK_INDEX % 2 == 0 )); then TASK=a; else TASK=b; fi
    python -m experiments.mnist.task_study train \
        --config "${STUDY_CONFIG}" --task "${TASK}" --replicates "${REPLICATE}" \
        --source-dir "${STUDY_ROOT}/sources" --device cuda
elif [[ "${STUDY_STAGE}" == compare-all-pairs ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    REPLICATE="${SLURM_ARRAY_TASK_ID:?}"
    if (( REPLICATE < 0 )); then echo "Expected nonnegative pair ID" >&2; exit 2; fi
    BASELINE="${STUDY_ROOT}/merging/pair_${REPLICATE}"
    python -m experiments.mnist.task_study merge \
        --config "${STUDY_CONFIG}" --replicates "${REPLICATE}" \
        --source-dir "${STUDY_ROOT}/sources" --output-dir "${BASELINE}" --device cuda
    python -m experiments.mnist.task_study diagnose \
        --config "${STUDY_CONFIG}" --replicates "${REPLICATE}" \
        --orbit-replication --orbit-depths 2 4 6 "${WARD_ARGS[@]}" --baseline-dir "${BASELINE}" \
        --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/reconstruction/pair_${REPLICATE}" --device cuda
elif [[ "${STUDY_STAGE}" == summarize-all-pairs ]]; then
    python -m experiments.mnist.task_study summarize \
        --config "${STUDY_CONFIG}" \
        --input-dirs "${STUDY_ROOT}"/merging/pair_{0,1,2,3,4} \
        --orbit-input-dirs "${STUDY_ROOT}"/reconstruction/pair_{0,1,2,3,4} \
        --output-dir "${STUDY_ROOT}/summary"
elif [[ "${STUDY_STAGE}" == train ]]; then
    case "${SLURM_ARRAY_TASK_ID:?}" in
        0) TASK=a ;;
        1) TASK=b ;;
        *) echo "Unexpected source array index" >&2; exit 2 ;;
    esac
    python -m experiments.mnist.task_study train \
        --config configs/mnist/stage1_disjoint_c4.json \
        --task "${TASK}" --source-dir "${STUDY_ROOT}/sources" --device cuda
elif [[ "${STUDY_STAGE}" == train-pairs ]]; then
    TASK_INDEX="${SLURM_ARRAY_TASK_ID:?}"
    if (( TASK_INDEX < 0 || TASK_INDEX > 7 )); then
        echo "Expected training array indices 0..7" >&2; exit 2
    fi
    REPLICATE=$(( TASK_INDEX / 2 + 1 ))
    if (( TASK_INDEX % 2 == 0 )); then TASK=a; else TASK=b; fi
    python -m experiments.mnist.task_study train \
        --config configs/mnist/stage1_disjoint_c4_5pairs.json \
        --task "${TASK}" --replicates "${REPLICATE}" \
        --source-dir "${STUDY_ROOT}/sources" --device cuda
elif [[ "${STUDY_STAGE}" == merge-pairs ]]; then
    REPLICATE="${SLURM_ARRAY_TASK_ID:?}"
    if (( REPLICATE < 1 || REPLICATE > 4 )); then
        echo "Expected merge array indices 1..4" >&2; exit 2
    fi
    python -m experiments.mnist.task_study merge \
        --config configs/mnist/stage1_disjoint_c4_5pairs.json \
        --replicates "${REPLICATE}" --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/merging_5pairs/pair_runs/pair_${REPLICATE}" \
        --device cuda
elif [[ "${STUDY_STAGE}" == summarize ]]; then
    python -m experiments.mnist.task_study summarize \
        --config configs/mnist/stage1_disjoint_c4_5pairs.json \
        --input-dirs "${STUDY_ROOT}/merging" \
          "${STUDY_ROOT}/merging_5pairs/pair_runs/pair_1" \
          "${STUDY_ROOT}/merging_5pairs/pair_runs/pair_2" \
          "${STUDY_ROOT}/merging_5pairs/pair_runs/pair_3" \
          "${STUDY_ROOT}/merging_5pairs/pair_runs/pair_4" \
        --output-dir "${STUDY_ROOT}/merging_5pairs"
elif [[ "${STUDY_STAGE}" == orbit-depths ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    REPLICATE="${SLURM_ARRAY_TASK_ID:?}"
    case "${REPLICATE}" in 0|1|2|3|4) ;; *) echo "Expected pair 0..4" >&2; exit 2 ;; esac
    if [[ "${REPLICATE}" == 1 ]]; then
        REFERENCE="${STUDY_ROOT}/weak_pair_orbits"
    else
        REFERENCE="${STUDY_ROOT}/orbit_replication/pair_${REPLICATE}"
    fi
    python -m experiments.mnist.task_study diagnose \
        --config configs/mnist/stage1_disjoint_c4_5pairs.json \
        --replicates "${REPLICATE}" --orbit-replication --orbit-depths 4 6 \
        --orbit-reference "${REFERENCE}" --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/orbit_depths/pair_${REPLICATE}" \
        --device cuda
elif [[ "${STUDY_STAGE}" == orbit-pairs ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    REPLICATE="${SLURM_ARRAY_TASK_ID:?}"
    case "${REPLICATE}" in 0|2|3|4) ;; *) echo "Expected replication pair 0,2,3,4" >&2; exit 2 ;; esac
    python -m experiments.mnist.task_study diagnose \
        --config configs/mnist/stage1_disjoint_c4_5pairs.json \
        --replicates "${REPLICATE}" --orbit-replication \
        --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/orbit_replication/pair_${REPLICATE}" \
        --device cuda
elif [[ "${STUDY_STAGE}" == weak-pair ]]; then
    python -m unittest discover -s tests -p 'test_orbit_merging.py' -v
    python -m experiments.mnist.task_study diagnose \
        --config configs/mnist/stage1_disjoint_c4_5pairs.json \
        --replicates 1 --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STAGE1_DIAGNOSTIC_OUTPUT:-${STUDY_ROOT}/weak_pair_orbits}" \
        --device cuda
elif [[ "${STUDY_STAGE}" == merge ]]; then
    python -m experiments.mnist.task_study merge \
        --config configs/mnist/stage1_disjoint_c4.json \
        --source-dir "${STUDY_ROOT}/sources" \
        --output-dir "${STUDY_ROOT}/merging" --device cuda
else
    echo "Unknown TASK_STUDY_STAGE=${STUDY_STAGE}" >&2
    exit 2
fi

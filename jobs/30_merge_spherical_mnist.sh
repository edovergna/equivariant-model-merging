#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-spherical-merge
#SBATCH --partition=gpu_a100
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-1%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from repository root}"
PHASE="${SPHERICAL_MERGE_PHASE:-official-controls}"
FIT_ROOT="${SPHERICAL_FIT_ROOT:-results/spherical_mnist/merging/fitted_fields/transfer_20261105}"
if [[ "${PHASE}" == task-sweep || "${PHASE}" == task-fit ]]; then
    FAMILY=s2cnn
    case "${SLURM_ARRAY_TASK_ID}" in
        0) PAIR=cross23 ;;
        1) PAIR=cross32 ;;
        2) PAIR=sameA ;;
        3) PAIR=sameB ;;
        *) exit 2 ;;
    esac
else
    case "${SLURM_ARRAY_TASK_ID}" in
        0) FAMILY=s2cnn ;;
        1) FAMILY=cnn ;;
        *) exit 2 ;;
    esac
fi
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1
source "${REPO_DIR}/.deps/spherical-mnist-env/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
# Compute nodes may inherit an ASCII locale; reports contain UTF-8 text.
export PYTHONUTF8=1
SPHERICAL_CUDA_LIBS="$(python -c "import glob,site; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/*/lib')))")"
export LD_LIBRARY_PATH="${SPHERICAL_CUDA_LIBS}:${LD_LIBRARY_PATH:-}"
python scripts/setup_spherical_mnist.py --check
case "${PHASE}" in
    fit-check)
        python experiments/spherical_mnist/zipit_protocol.py fit-check --device cuda \
            --output-dir "${FIT_ROOT}/gpu_check_${SLURM_JOB_ID}" "$@"
        ;;
    task-fit)
        python experiments/spherical_mnist/zipit_protocol.py task-fit --family s2cnn \
            --matching-policy constant-fallback --pair "${PAIR}" --depths 1 2 --betas 1 \
            --output-dir "${FIT_ROOT}/${PAIR}" "$@"
        ;;
    task-fit-report)
        python experiments/spherical_mnist/zipit_protocol.py task-fit-report --device cpu \
            --parent-run "${FIT_ROOT}" --output-dir "${FIT_ROOT}/summary" "$@"
        ;;
    task-sweep)
        python experiments/spherical_mnist/zipit_protocol.py task-sweep --family s2cnn \
            --matching-policy constant-fallback --pair "${PAIR}" \
            --output-dir "results/spherical_mnist/merging/task_sweeps/job_${SLURM_ARRAY_JOB_ID}/${PAIR}" "$@"
        ;;
    fallback-controls)
        python experiments/spherical_mnist/zipit_protocol.py controls --family "${FAMILY}" \
            --matching-policy constant-fallback \
            --output-dir "results/spherical_mnist/merging/fallback_controls/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    fallback-sweep)
        python experiments/spherical_mnist/zipit_protocol.py sweep --family "${FAMILY}" \
            --matching-policy constant-fallback \
            --controls-dir "results/spherical_mnist/merging/fallback_controls/job_${SPHERICAL_CONTROLS_JOB:?Set fallback controls job ID}/${FAMILY}" \
            --output-dir "results/spherical_mnist/merging/fallback_sweeps/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    duplicate-trace)
        python experiments/spherical_mnist/zipit_protocol.py trace --family "${FAMILY}" \
            --output-dir "results/spherical_mnist/merging/duplicate_traces/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    official-controls)
        python experiments/spherical_mnist/zipit_protocol.py controls --family "${FAMILY}" \
            --output-dir "results/spherical_mnist/merging/official_controls/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    official-sweep)
        python experiments/spherical_mnist/zipit_protocol.py sweep --family "${FAMILY}" \
            --controls-dir "results/spherical_mnist/merging/official_controls/job_${SPHERICAL_CONTROLS_JOB:?Set controls job ID}/${FAMILY}" \
            --output-dir "results/spherical_mnist/merging/official_sweeps/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    controls)
        python experiments/spherical_mnist/merging.py controls --family "${FAMILY}" \
            --output-dir "results/spherical_mnist/merging/controls/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    sweep)
        python experiments/spherical_mnist/merging.py sweep --family "${FAMILY}" \
            --controls-dir "results/spherical_mnist/merging/controls/job_${SPHERICAL_CONTROLS_JOB:?Set controls job ID}/${FAMILY}" \
            --output-dir "results/spherical_mnist/merging/sweeps/job_${SLURM_ARRAY_JOB_ID}/${FAMILY}" "$@"
        ;;
    *) printf 'Unknown merge phase: %s\n' "${PHASE}" >&2; exit 2 ;;
esac

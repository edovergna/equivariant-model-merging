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
PHASE="${SPHERICAL_MERGE_PHASE:-controls}"
case "${SLURM_ARRAY_TASK_ID}" in
    0) FAMILY=s2cnn ;;
    1) FAMILY=cnn ;;
    *) exit 2 ;;
esac
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1
source "${REPO_DIR}/.deps/spherical-mnist-env/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
SPHERICAL_CUDA_LIBS="$(python -c "import glob,site; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/*/lib')))")"
export LD_LIBRARY_PATH="${SPHERICAL_CUDA_LIBS}:${LD_LIBRARY_PATH:-}"
python scripts/setup_spherical_mnist.py --check
case "${PHASE}" in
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

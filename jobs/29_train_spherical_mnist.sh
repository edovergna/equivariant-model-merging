#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-spherical
#SBATCH --partition=gpu_a100
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-1%2
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
FAMILY="${SPHERICAL_FAMILY:?Set by the setup/timing dispatcher}"
TASK="${SPHERICAL_TASK:-all}"
case "${FAMILY}" in s2cnn|cnn) ;; *) exit 2 ;; esac
case "${TASK}" in all|digits0_4|digits5_9) ;; *) exit 2 ;; esac
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1
source "${REPO_DIR}/.deps/spherical-mnist-env/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUTF8=1
SPHERICAL_CUDA_LIBS="$(python -c "import glob,site; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/*/lib')))")"
export LD_LIBRARY_PATH="${SPHERICAL_CUDA_LIBS}:${LD_LIBRARY_PATH:-}"
python scripts/setup_spherical_mnist.py --check
if [[ "${SPHERICAL_COMMAND:-train}" == check-tasks ]]; then
    python experiments/spherical_mnist/run.py check-tasks --device cuda \
        --config "${SPHERICAL_CONFIG:-configs/spherical_mnist/pilot.yaml}" \
        --output-dir "results/spherical_mnist/task_checks/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
[[ "${SPHERICAL_COMMAND:-train}" == train ]] || exit 2
if [[ "${TASK}" == all ]]; then
    OUTPUT_DIR="results/spherical_mnist/classification/${FAMILY}/seed_${SLURM_ARRAY_TASK_ID}"
else
    OUTPUT_DIR="results/spherical_mnist/classification/${TASK}/${FAMILY}/seed_${SLURM_ARRAY_TASK_ID}"
fi
python experiments/spherical_mnist/run.py train --family "${FAMILY}" --seed "${SLURM_ARRAY_TASK_ID}" \
    --task "${TASK}" \
    --config "${SPHERICAL_CONFIG:-configs/spherical_mnist/pilot.yaml}" \
    --output-dir "${OUTPUT_DIR}"

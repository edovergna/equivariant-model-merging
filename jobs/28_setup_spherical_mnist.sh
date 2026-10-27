#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-spherical-setup
#SBATCH --partition=gpu_a100
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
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
python experiments/spherical_mnist/run.py check --device cuda
python experiments/spherical_mnist/run.py prepare
TIMING_DIR="results/spherical_mnist/timing/job_${SLURM_JOB_ID}"
for FAMILY in s2cnn cnn; do
    python experiments/spherical_mnist/run.py benchmark --family "${FAMILY}" --output-dir "${TIMING_DIR}/${FAMILY}"
done
python experiments/spherical_mnist/run.py dispatch --output-dir "${TIMING_DIR}"

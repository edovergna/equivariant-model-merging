#!/usr/bin/env bash
#SBATCH --job-name=standing-test
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:40:00
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
index=${SLURM_ARRAY_TASK_ID:?}
case "$1" in
    cifar10) count=5 ;;
    pathmnist) count=3 ;;
esac
groups=(C4 D4)
group=${groups[$((index / count))]}
pair=$((index % count))
if [[ $1 == cifar10 ]]; then
    source_run=results/paper_cifar_20261124
    standing=results/cifar_standing_c4_d4_five_pairs_20261201/cases
else
    source_runs=(results/pathmnist_c4_d4_pair0_20261130 results/pathmnist_c4_d4_pair1_20261201 results/pathmnist_c4_d4_pair2_20261201)
    source_run=${source_runs[$pair]}
    if (( pair == 0 )); then
        standing=results/pathmnist_standing_pair0_retry_20261201
    else
        standing="$3/pathmnist_pair$pair"
    fi
fi
python -m scripts.evaluate_standing_test --dataset "$1" --output "$2" --source "$source_run" \
    --standing "$standing" --group "$group" --pair "$pair"

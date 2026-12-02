#!/usr/bin/env bash
#SBATCH --job-name=cifar-standing
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=3,9
set -euo pipefail
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
index=${SLURM_ARRAY_TASK_ID:?}
if [[ -n ${STANDING_GROUP:-} ]]; then
    pair=$((index / 2))
    case $((index % 2)) in
        0) depth=3 ;;
        1) depth=9 ;;
    esac
    source_run="${STANDING_SOURCE:?}/$STANDING_GROUP"
    output="${STANDING_OUT:?}/$STANDING_GROUP/pair_$pair/blocks_$depth"
else
    pair=0
    depth=$index
    source_run=results/paper_cifar_20261124/C4
    output="${STANDING_OUT:?}/blocks_$depth"
fi
python -m experiments.cifar_standing --source "$source_run" --output "$output" --depth "$depth" --pair "$pair"

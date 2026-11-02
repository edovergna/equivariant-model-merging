#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-qm9-multitask
#SBATCH --partition=gpu_a100
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from repository root}"
ENV_DIR="${PLATONIC_QM9_ENV:-${REPO_DIR}/.deps/platonic-qm9-env}"
MERGE_COMMAND="${QM9_MERGE_COMMAND:-merge}"
case "${MERGE_COMMAND}" in
    merge) RESULT_KIND=multitask_merging ;;
    graph-merge) RESULT_KIND=graph_merging ;;
    diagnose) RESULT_KIND=graph_diagnostics ;;
    self-check) RESULT_KIND=self_merge_controls ;;
    pair-probe) RESULT_KIND=single_pair_diagnostics ;;
    input-probe) RESULT_KIND=input_diagnostics ;;
    width-sweep) RESULT_KIND=width_diagnostics ;;
    block-probe) RESULT_KIND=block_diagnostics ;;
    matcher-audit) RESULT_KIND=matcher_audit ;;
    compare-zipit) RESULT_KIND=zipit_comparison ;;
    orientation-probe) RESULT_KIND=orientation_diagnostics ;;
    subspace-probe) RESULT_KIND=subspace_diagnostics ;;
    subspace-block) RESULT_KIND=subspace_block_diagnostics ;;
    shared-ffn) RESULT_KIND=shared_ffn ;;
    *) printf 'Unknown merge command: %s\n' "${MERGE_COMMAND}" >&2; exit 1 ;;
esac
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${ENV_DIR}/bin/activate"
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python scripts/setup_platonic_qm9.py
python experiments/qm9/run.py "${MERGE_COMMAND}" \
    --output-dir "results/qm9/${RESULT_KIND}/job_${SLURM_JOB_ID}" "$@"

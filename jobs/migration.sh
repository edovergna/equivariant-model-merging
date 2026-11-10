#!/usr/bin/env bash
#SBATCH --job-name=equi-migration-base
#SBATCH --partition=rome
#SBATCH --gpus=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
if [[ "${MIGRATION_STAGE:?Set base or delta}" == base ]]; then
    python3 scripts/migrate_workspace.py pack --output "${MIGRATION_OUTPUT:?}" \
        --exclude "${FIT_LAUNCH:?Set the active ablation directory}"
elif [[ "${MIGRATION_STAGE}" == delta ]]; then
    python3 - "${FIT_LAUNCH:?}/summary/complete.json" <<'PY'
import json,sys
complete=json.load(open(sys.argv[1]))
assert complete['all_passed'] and not complete['source_training'] and not complete['test_evaluated']
PY
    LOGS=()
    for LOG in jobs/slurm-equi-fit-*.out; do [[ -f "${LOG}" ]] && LOGS+=("${LOG}"); done
    python3 scripts/migrate_workspace.py pack --output "${MIGRATION_OUTPUT:?}" --name artifacts-ablation \
        --include "${FIT_LAUNCH}" "${LOGS[@]}"
else
    echo "Unknown MIGRATION_STAGE" >&2; exit 2
fi

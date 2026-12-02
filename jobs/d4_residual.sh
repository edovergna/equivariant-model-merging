#!/usr/bin/env bash
#SBATCH --job-name=equi-d4-residual
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
export OMP_NUM_THREADS=4
LAUNCH="${D4_LAUNCH:?}"
# Execute the frozen source snapshot, independent of subsequent working-tree edits.
cd "${LAUNCH}/code"
python -m experiments.planar.d4_residual verify --launch "${LAUNCH}"
case "${D4_STAGE:?}" in
  gate)
    python -m unittest tests.test_d4_residual \
      tests.test_residual_merging.ResidualMergingTests.test_full_native_export_and_all_uncompressed_duplicate_paths \
      tests.test_residual_merging.ResidualMergingTests.test_full_fitted_backbone_head_invariance_checkpoint_and_flops \
      tests.test_residual_merging.ResidualMergingTests.test_regular_output_coordinates_are_canonical_not_just_isomorphic
    python -m experiments.planar.d4_residual synthetic-gate --output "${LAUNCH}/synthetic_gate" --device cuda
    python -m experiments.planar.residual check --config "${LAUNCH}/config.json" \
      --data-root data --output-dir "${LAUNCH}/source_gate" --device cuda
    python -m experiments.planar.residual time --config "${LAUNCH}/config.json" \
      --data-root data --output-dir "${LAUNCH}/timing" --device cuda
    python - "${LAUNCH}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = json.loads((root / 'timing/timing.json').read_text())['rows']
assert all(r['estimated_run_hours'] * 1.5 < 6 for r in rows), 'Conservative source estimate exceeds six-hour allocation'
(root / 'gate_complete.json').write_text(json.dumps(dict(passed=True, source_time_limit_hours=6, timing=rows, test_evaluated=False), indent=2)+'\n')
PY
    ;;
  train)
    INDEX="${SLURM_ARRAY_TASK_ID:?}"
    if (( INDEX<0 || INDEX>9 )); then exit 2; fi
    PAIR=$((INDEX/2))
    if (( INDEX%2==0 )); then TASK=a; else TASK=b; fi
    python -m experiments.planar.residual train --config "${LAUNCH}/config.json" \
      --data-root data --output-dir "${LAUNCH}/sources" --device cuda --task "${TASK}" --replicates "${PAIR}"
    ;;
  merge-gate)
    python -m experiments.planar.d4_residual merge-gate --launch "${LAUNCH}" --pair 0 --device cuda
    ;;
  merge)
    python -m experiments.planar.d4_residual merge --launch "${LAUNCH}" --pair "${SLURM_ARRAY_TASK_ID:?}" --device cuda
    ;;
  summary)
    python -m experiments.planar.d4_residual summary --launch "${LAUNCH}"
    ;;
  *) echo "Unknown D4_STAGE" >&2; exit 2 ;;
esac

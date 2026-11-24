# Equivariant Model Merging

Merge independently initialized models for separate tasks while preserving a
finite-group symmetry. The current paper method uses group-closed regular-field
matching, mean/copy maps, optional anchored reconstruction fitting, and residual
network transport. Source weights are frozen during merging.

## Start here

- [Current evidence and artifact locations](PROJECT_STATUS.md).
- [Unfitted method and proof guide](docs/unfitted-method-proof-guide.md).
- [Fitting derivation and attribution](docs/reconstruction-fit-derivation.md).
- [C4 capacity, compression, replication and fitting ablations](docs/cifar10-width-study.md).
- [D4 residual experiments](docs/d4-residual-confirmation.md).
- [Matched controls and ordinary ResNet experiments](docs/matched-residual-comparison.md).
- [Cluster launchers](jobs/README.md).

The main paper table reports original scalar ZipIt, scalar ZipIt + fitting,
unfitted equivariant merging, and fitted equivariant merging, with measured
inference FLOPs. Scalar Ward is retained as a supporting control, not a main-table
row. All current performance numbers are development-validation results; the
reserved test set has not been used by the current residual studies.

## Code map

| Path | Purpose |
|---|---|
| `common/reconstruction.py` | Anchored ridge fit and pseudoinverse maps |
| `experiments/mnist/finite_group.py` | C4/D4 actions and group operations |
| `experiments/mnist/orbit_merging.py` | Group-closed matching, map fitting and symmetry audits |
| `experiments/mnist/residual.py` | Equivariant residual sources and training |
| `experiments/mnist/residual_merging.py` | Layer/shortcut transport, comparisons, normalization and evaluation |
| `experiments/mnist/d4_residual.py` | Frozen D4 study and verification |
| `experiments/mnist/target_width.py`, `unfitted_check.py`, `fit_ablation.py` | Compression and fitting ablations |
| `experiments/mnist/ordinary_*.py` | Ordinary ResNet portability/control experiments |
| `scripts/` | Environment setup, retained summary and figure tools |
| `configs/`, `jobs/`, `tests/` | Reproduction configurations, launchers and checks |

The `experiments/mnist` name is historical: these modules also handle CIFAR-10
and Fashion-MNIST. The earlier `run`, `study`, `task_study`, `disjoint_tasks`,
`alignment`, `zipit`, and `zipit_eq` modules remain because current runners/tests
import them. They are not disposable one-off scripts. Renaming or splitting these
modules would require a separate refactor and checkpoint compatibility review.

## Environment and validation

For a fresh installation, install an appropriate PyTorch/torchvision pair first,
then use `python scripts/setup_environment.py`. This installs the pinned escnn
and lie-learn sources without replacing an already compatible PyTorch build.
`requirements-cluster.txt` records the working cluster constraints;
`jobs/00_setup_environment.sh` rebuilds and validates that cluster environment.

On the existing cluster environment:

```bash
module load 2023 Python/3.11.3-GCCcore-12.3.0
source "$HOME/.venvs/equi-mm/bin/activate"
python -m unittest discover -s tests -v
```

Run checks before source training. Launchers require explicit stage/configuration
variables; see [the launcher guide](jobs/README.md). Use fresh output directories
for changed protocols, and retain calibration IDs, source hashes and manifests.

## Results, manuscripts and provenance

- `results/` holds current source checkpoints, immutable launch snapshots,
  predictions, validation receipts and plots; it is ignored by Git.
- `overleaf/iclr2027/` holds the local manuscript sources and PDF. The separately
  supplied `Equivariant_ZipIt.pdf` is the latest reviewed user draft; the local
  LaTeX may lag edits made in Overleaf.
- `.deps/ZipIt`, its pinned reference metadata in `patches/zipit/`, and upstream
  escnn code/licenses in `third_party/` are required provenance/dependencies.
- `.migration-roots.json` and `common.runtime.artifact_path` are retained because
  current manifests contain historical absolute checkpoint paths. They preserve
  access without rewriting frozen provenance.

## Retired material

The 2026-11-24 cleanup moved obsolete entry points, the separate QM9/spherical
workflows, migration packaging tools, historical notes, old job logs and earlier
result trees into `archive/20261124_repository_cleanup/`. Current C4/D4 results,
source checkpoints, snapshots, tests and supporting controls retain their paths.
No training or merge jobs were launched as part of cleanup.

The local archive is ignored by Git. `manifest.json` records each move;
`retired/` preserves original relative paths and `before/` holds originals of
rewritten files. Restore an item by moving it from `retired/<original path>` back
to that path, without overwriting an existing destination. Restore a historical
workflow together with its dependencies before running it. Tracked historical
files also remain in Git history at `3e56736`. Back up the local archive separately
if deleting this workspace; archiving cleans the active tree, not disk usage.

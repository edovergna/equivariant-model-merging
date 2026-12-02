# Equivariant Model Merging

Merge independently initialized models for separate tasks while preserving a
finite-group symmetry. The current paper method uses group-closed regular-field
matching, mean/copy maps, optional anchored reconstruction fitting, and residual
network transport. Source weights are frozen during merging.

## Paper experiments

The [evaluation plan](docs/paper-evaluation-plan.md) specifies seven dataset/group
settings, five source pairs per setting, baseline families, accuracy and
symmetry tables, and the width and transformed-test studies.

| Path | Contents |
|---|---|
| `training/` | Backbones, datasets, training engine and pair workflow |
| `merging/` | Matching, reconstruction fitting, operator transport, baseline runners |
| `evaluation/` | Frozen test evaluation, scoring and paper tables |
| `configs/`, `jobs/`, `tests/` | Configurations, Slurm adapters and regression checks |
| `experiments/`, `common/`, `scripts/` | Historical workflows and compatibility paths |

CIFAR-10, PathMNIST, and ModelNet40 are the active workflows. A small
compatibility module loads ZipMap objects in the original CIFAR-10 checkpoints.
New work can use one entry point from the repository root:

```bash
python main.py methods
python main.py train pathmnist C4 --pair 3 --fields 18 36 72 \
  --output results/pathmnist_c4_f18_pair3
python main.py merge pathmnist C4 --pair 3 --depth 9 \
  --source results/pathmnist_c4_f18_pair3 --output results/pathmnist_c4_f18_pair3_merge \
  --method equizipit --method equizipit_fit --method zipit --method zipit_fit
```

`train` prepares the source run and trains both specialists by default.
Run `prepare` first and use `train --task a` or `train --task b` for separate
training jobs. Use distinct source directories per PathMNIST and ModelNet40
pair and architecture. CIFAR-10 can share a source directory across pairs
trained with the same config. The CIFAR-10 merge output directory is the
depth directory itself, such as `<pair-merge-root>/blocks_9`. A projected
method automatically includes its scalar predecessor. Omit `--method` for
a complete suite. Use a fresh merge directory when changing the method list.

Use `python -m evaluation.planar_test --help` or
`python -m evaluation.modelnet40_test --help` to score frozen checkpoints.
For a CIFAR-10 run created with `main.py`, use `--direct-paths` and give the
parent directory of the depth outputs as `--standing`. Use a separate test
output directory when adding `--transform-seed`. The current evidence and
historical artifact paths are indexed in [PROJECT_STATUS.md](PROJECT_STATUS.md).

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

## Historical material

The duplicate workflow archive, failed-run checkpoints, and retired MNIST,
QM9, and spherical-MNIST outputs were permanently removed. Git history
contains tracked historical launchers and scripts. The remaining
`archive/20261124_repository_cleanup/` material includes older manuscript
sources and historical evidence.

Current source and merge checkpoints, predictions, and frozen run receipts
retain their paths. For PathMNIST D4 pairs 1 and 2, the completed retries
supply the checkpoints and the original run directories retain failure receipts.

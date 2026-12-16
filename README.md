# EquiZipIt!

![Figure 1. EquiZipIt! shares a backbone while retaining two task heads. A local reconstruction fit refines the shared feature coordinates.](assets/figure-1.png)

EquiZipIt! merges independently trained equivariant residual CNNs while preserving their prescribed finite-group action. The specialists retain separate classification heads for their disjoint tasks. The method freezes the specialists and uses unlabeled training inputs for matching, reconstruction fitting, and normalization recalibration.

## Reproducing the experiments

Section 3 of the paper describes the equivariant merging rules. Section 4 describes anchored reconstruction fitting.

| Paper section | Experiment | Reproduction entry point |
| --- | --- | --- |
| §5.2–5.3 | Full and partial sharing on official test data | [main.sh](jobs/main.sh) |
| Appendix B | Hidden equivariance and output invariance probes | [symmetry.sh](jobs/symmetry.sh) |
| Appendix C.1 | Fitted versus unfitted calibration reconstruction and paired test accuracy | [fitting.sh](jobs/fitting.sh) |
| §5.4 and Appendix C.2 | Full-sharing comparison with scalar ZipIt!, including correctness under every prescribed group action | [scalar.sh](jobs/scalar.sh) |
| Appendix D | Validation width ablation on CIFAR-10 C4 and PathMNIST D4 | [width.sh](jobs/width.sh) |
| Appendix E | Ward versus the group-constrained ZipIt! selection rule, with and without fitting | [matching.sh](jobs/matching.sh) |
| Appendices F and G | Baseline implementations and specialist architectures | [merging/](merging/), [configs/](configs/) |

## Setup

Use Python 3.11 and a compatible PyTorch and torchvision build. Run `python scripts/setup_environment.py` to install the pinned escnn, lie-learn, and ZipIt sources. The SURF setup job is [00_setup_environment.sh](jobs/00_setup_environment.sh). To use an existing environment with the Slurm launchers, set `EQUI_MM_PYTHON` to its Python executable.

Place the official datasets at these paths relative to the repository root.

| Dataset | Local data |
| --- | --- |
| CIFAR-10 | Download with `python -c "from torchvision.datasets import CIFAR10; CIFAR10('data', download=True)"`. |
| PathMNIST | [MedMNIST 28×28](https://zenodo.org/records/10519652) at `data/pathmnist/pathmnist.npz` |
| ModelNet40 | [Official ModelNet40 ZIP](https://modelnet.cs.princeton.edu/ModelNet40.zip) at `data/modelnet40/ModelNet40.zip` |

## Train specialists

Submit from the repository root. The same launcher handles every dataset and group. Five pairs use seed IDs `0–4`. Pair `p` uses specialist seeds `p` and `10000+p`.

```bash
RUN=results/reproduction
for setting in "cifar10 C4" "cifar10 D4" "pathmnist C4" "pathmnist D4" "modelnet40 D4" "modelnet40 T"; do
    read -r dataset group <<< "$setting"
    sbatch --array=0-4 jobs/train_specialists.sh "$RUN" "$dataset" "$group" 5
done
```

The optional arguments after the pair count are the first pair ID and the first-stage width. Width `w` gives stage widths `(w, 2w, 4w)`. The paper widths are 25/20 for CIFAR-10 C4/D4, 17/15 for PathMNIST C4/D4, and 12 for both ModelNet40 groups. `D4` under ModelNet40 denotes the eight proper rotations that preserve the vertical axis as an unoriented line. Override the Slurm partition with `sbatch --partition=…` for other clusters.

For Appendix D, train the remaining widths using the same launcher. The paper-width pairs above are reused.

```bash
for width in 20 21 22 23 24; do
    sbatch --array=0-2 jobs/train_specialists.sh "$RUN" cifar10 C4 3 0 "$width"
done
for width in 10 11 12 13 14 16 17; do
    sbatch --array=0-2 jobs/train_specialists.sh "$RUN" pathmnist D4 3 1 "$width"
done
```

## Run the paper experiments

The main job merges the validation-selected specialists using unlabeled training inputs and evaluates the resulting models on the official test splits. All three datasets use the original training views for merge calibration. The scalar and matching jobs reuse the full-sharing artifacts. The width job uses the width-sweep specialists and scores the merges on validation data.

```bash
sbatch --array=0-29 jobs/main.sh "$RUN"
# After the main array finishes:
sbatch --array=0-29 jobs/scalar.sh "$RUN"
sbatch --array=0-29 jobs/matching.sh "$RUN"
sbatch jobs/symmetry.sh "$RUN"
sbatch jobs/fitting.sh "$RUN"
sbatch --array=0-45 jobs/width.sh "$RUN"
```

List the case ordering or summarize completed runs from the configured Python environment.

```bash
python -m evaluation.paper width "$RUN" --list
for experiment in main scalar matching width symmetry fitting; do
    python -m evaluation.paper "$experiment" "$RUN" --summary
done
python -m evaluation.width_plot "$RUN/width.csv" "$RUN/planar-width-ablation.tex"
```

The CSV summaries report the sample mean and standard deviation across pairs and retain the maximum for symmetry probes. Accuracy is stored as a fraction and FLOPs as operations per input. The width results are from validation data. Each run also saves per-pair results, protocol records, and checkpoint hashes.

For a single pair or method, use `python main.py train --help`, `python main.py merge --help`, and `python main.py methods`. The paper launchers select the full reported method suite. Training, merging, and evaluation live in [training/](training/), [merging/](merging/), and [evaluation/](evaluation/).

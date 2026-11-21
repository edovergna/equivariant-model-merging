# Equivariant Model Merging

We merge independently initialized, separate-task models while preserving
geometric symmetry. Start with [project status](PROJECT_STATUS.md) and the
[project brief](EQUIVARIANT_MERGING_BRIEF.md).

The residual-CNN studies cover C4 and noncommutative D4, full-backbone merging,
capacity/compression sweeps, and unfitted versus fitted maps. On CIFAR-10, the
five-pair C4 ×4 study reaches **87.54% task-average / 67.05% joint accuracy**
with equivariant fitting. Parameter-matched D4 reaches **85.36% / 64.98%**,
while fitted scalar ZipIt reaches **88.81% / 70.44%** on those D4 sources.
Equivariance is preserved numerically; fitting helps but does not close every
accuracy gap. These are development-validation results; the test set is reserved.

Current method and experiment documentation:

- [Unfitted construction and proofs](docs/unfitted-method-proof-guide.md).
- [Reconstruction fitting, derivation and prior art](docs/reconstruction-fit-derivation.md).
- [C4 capacity, replication, target-width and unfitted studies](docs/cifar10-width-study.md).
- [D4 scalar-width and parameter-matched confirmations](docs/d4-residual-confirmation.md).
- [Matched comparisons and ordinary ResNet portability](docs/matched-residual-comparison.md).

Experiment entry points:

- `jobs/stage2_residual_mnist.sh`, `jobs/stage3_residual_cifar10.sh`: sources and diagnostics.
- `jobs/residual_matched.sh`, `jobs/residual_width.sh`, `jobs/width4_replication.sh`: C4 merges and replication.
- `jobs/target_width.sh`, `jobs/unfitted_check.sh`: compression and paired fitting ablations.
- `jobs/d4_residual.sh`: frozen D4 gate, sources, comparisons and verified summary.
- `jobs/ordinary_resnet_*.sh`: ordinary ResNet fitting control.
- `scripts/plot_capacity_3d.py`, `scripts/visualize_regular_map.py`: scientific figures and map audits.

See [jobs/README.md](jobs/README.md) for the broader launcher catalog. Frozen
launch manifests, checkpoints and generated reports stay under ignored
`results/`; manuscript drafts stay under ignored `overleaf/`. Older workflow
notes below are historical. Transfer tooling is documented separately in
[cluster transfer](docs/cluster-migration.md).

## Earlier CNN study: fitted equivariant maps, 15 D4 pairs

At two shared convolutions, fitting dense equivariant decoder maps improves
task-aware validation accuracy from 72.70 +/- 7.01% (equal-average mixed
maps) to 80.97 +/- 3.72% (half fit) and 83.59 +/- 3.02% (full fit).
Both fitted variants improve all fifteen pairs and both tasks on every pair.
Original scalar ZipIt gives 72.53 +/- 5.09%, scalar Ward 75.16 +/- 4.51%.
Output representations, widths and BN affine initialization are fixed;
equivariance is preserved. All 90 comparison prediction rows were independently
verified and all fifteen equal-average controls reproduce exactly.
See [the design and completed findings](docs/fitted-equivariant-maps.md).

## Completed validation: scalar Ward and 15 independent D4 pairs

The scalar reconstruction control and ten additional D4 Fashion-MNIST pairs
are complete. At two shared convolutions, all-15-pair task means are official
scalar ZipIt 72.53%, scalar Ward 75.16%, regular Ward 66.25%, mixed Ward 72.70%.
Mixed retains equivariance, but the initial mean advantage over official ZipIt
did not replicate on the ten new pairs (72.38% versus 73.89%). The paired
all-pair difference is +0.17 points, 95% CI [-4.86, +5.20].
See [the full findings and fixed design](docs/d4-confirmation.md).
Outputs use `summary_control_5pairs/` and `summary_15pairs/` under the existing
D4 root; original five-pair results and timing measurements remain unchanged.

## Initial five-pair results: D4 Fashion-MNIST

The current reconstruction matcher and shared-network adapter now support
all D4 rotations/reflections. The authorized study keeps the Fashion-MNIST
class split, five source pairs and 2/4/6 sharing depths, matching C4 scalar
convolution widths. All jobs completed: mixed reconstruction reaches
73.33 +/- 4.67% at depth two versus scalar 69.81 +/- 5.97%, winning 4/5 pairs.
All 120 duplicate checks pass and symmetry is retained. GPU timing reveals
that the current shallow mixed implementation is slower than the equivalent
exported unmerged pair despite fewer convolution FLOPs.
See [the protocol](docs/fashion-d4.md) and
[the detailed method explanation](docs/orbit-merging-explained.md).

## Completed: C4 Fashion-MNIST validation

The completed experiment freezes the MNIST matching rules and changes the data to
Fashion-MNIST: disjoint class IDs 0–4/5–9, ten independently trained sources,
five pairs and 2/4/6 shared convolutions. The same scalar and equivariant
controls, calibration, BN policy and evaluation are retained. See
[the frozen protocol](docs/fashion-cnn.md) and [jobs](jobs/README.md).
At two shared convolutions, scalar/regular/mixed task means are
64.92/67.13/69.15%, with equivariance retained by reconstruction variants.
The mixed average improvement is seed-dependent (2/5 wins), and deeper
sharing remains lossy. All 120 official duplicate fixtures passed on trained
sources. Outputs use `results/stage1/fashion_c4/`; the joined table is
`summary/comparison.md` there.

## Completed experiment: separate-task MNIST C4 CNNs

The five-pair disjoint-task experiment is complete: digits 0–4 and 5–9,
independent initializations, and 2/4/6 shared convolutions. With two shared
convolutions and beta=1, group-aware merging reaches **80.56 +/- 9.53%** mean
task accuracy versus **84.80 +/- 3.26%** for the official scalar-matcher
baseline. The initial single-pair advantage did not replicate. Group-coordinate
alignment helps over the phase-blind whole-field control, while deeper sharing
remains substantially lossy. See
[the findings and reproduction commands](docs/disjoint-cnn-findings.md).
The complete five-pair report is saved in
`results/stage1/disjoint_c4/merging_5pairs/`.

The reconstruction-based follow-up has now been replicated on all five pairs:
regular fields reach 83.19 +/- 3.08% and mixed orbits reach 83.79 +/- 4.90%,
while preserving equivariance. The completed four/six-convolution sweep gives
regular reconstruction 62.25/45.91% and mixed reconstruction 59.24/44.53%,
versus scalar 59.77/40.80%. See the
[constraint audit and experiment](docs/weak-pair-constraints.md).

## Foundation: a small same-task C4 CNN

Start with two differently seeded, same-task MNIST models and native escnn
checkpoints. The first comparison contains both sources, a probability ensemble,
plain parameter averaging, and activation-based whole-field permutation alignment
followed by averaging. These are foundations for a later structured ZipIt merge.
No gradient updates are used during merging.

The six-block model is adapted from the author's pinned escnn tutorial. Hidden
features are regular C4 fields; group pooling precedes the invariant classifier.
The controlled task uses ordinary MNIST with exact quarter-turn augmentation,
not the tutorial's arbitrary-angle rotated-MNIST benchmark. See
[upstream provenance and all adaptations](third_party/escnn/README.md).

## Environment

Keep the existing `equi-mm` environment. For a fresh installation:

```bash
conda env create -f environment.yml
conda activate equi-mm
python scripts/setup_environment.py
```

Install a compatible CUDA torch/torchvision pair first if needed; setup preserves
an existing compatible pair. Dependencies include `escnn==1.0.11` and a pinned,
unmodified lie-learn checkout. The optional `py3nj` backend is unused for C4/D4;
its missing-dependency warning is expected. Do not install molecular or spherical
dependencies into this planar environment.

## Run the first experiment

From the repository root:

```bash
python -m unittest discover -s tests -v
python -m experiments.mnist.study run \
  --config configs/mnist/stage1_smoke.json \
  --output-dir results/stage1/smoke --device auto --download
```

This trains seeds 0 and 1 for two epochs on 512 training images, evaluates 128
validation images under all four C4 actions, and writes the comparison. It tests
execution and correctness, not convergence or accuracy. For cluster execution,
see [jobs/README.md](jobs/README.md).
The completed CPU smoke is recorded in [the verification note](docs/stage1-smoke.md).

Training and merging can also be run separately with the same arguments:

```bash
python -m experiments.mnist.study train --output-dir results/stage1/smoke --device auto
python -m experiments.mnist.study merge --output-dir results/stage1/smoke --device auto
```

Completed training runs are retained; incomplete training runs and existing
merge directories are never silently overwritten. Choose a new output directory
when changing the protocol. The longer `configs/mnist/stage1_pilot.json` uses
quarter-width fields and the tutorial optimizer settings with the full 55k/5k
development split. It is a proposed convergence pilot, not a completed result.

## Outputs and guarantees

Under the chosen output directory:

- `training/`: immutable split indices, source configuration, training curves,
  best/last native checkpoints and completion markers.
- `merging/report.md`, `results.csv`, `results.json`: source/ensemble/merge
  accuracy, changes from source mean, parameter counts, sharing, calibration
  sizes, runtime and output invariance. Raw BN moments and training-only BN
  resets are reported separately for every baseline.
- `merging/protocol.json`, `matching.json`, `correlations.pt`: source hashes,
  actual representation matrices/slices, exact calibration indices, pinned
  upstream provenance, permutations and matching statistics.
- `merging/checks.json`: known and selected legal permutation recovery,
  expanded-filter transport, intertwining, exact self-average and strict
  save/reload with train/eval cache transitions. Hidden-feature equivariance
  at every convolution block is recorded in `results.json` on a training probe.

The alignment score is post-activation Pearson correlation with corresponding
images, orientation components and spatial locations flattened together.
Hungarian matching pairs whole fields across sources; it does not average away
the orientation axis. Convolution coefficients are transported only between
identical representation/basis blocks, and their expanded filters are checked.
This is a conservative permutation baseline, not the official ZipIt matcher.
No test data is used by the study; use validation while developing the method.

## Increasing complexity

| Stage | New problem | Status |
|---|---|---|
| Small C4 CNN | Native coefficient transport, BN, exact permutations and averaging | Active; short CPU end-to-end run verified |
| Structured CNN compression | Within/across-source matching, right-regular alignment, depth/width tradeoffs | Next, after reviewing the baseline |
| C4 Wide ResNet / CIFAR-10 | Residual coordinate constraints and regular-to-trivial readout | Source inspected; [plan](configs/cifar10/wrn_c4_plan.json), execution gated |
| Separate classification tasks | Separate heads, task-aware and joint evaluation, multiple seed pairs | Later |
| Platonic Transformers | Normalization, attention, nonlinear compression, actual cost savings | Deferred; previous diagnostics preserved |

Whole-field maps are sufficient, not necessary, for equivariance. Prior
transformer results make this restriction a hypothesis to test, not a universal
design requirement. See the [plan and qualifications](docs/research-plan.md).

## Previous research

Existing experiments, checkpoints, results, manuscript and Slurm jobs retain
their paths. No history has been rewritten. The pre-reset research is also
preserved on `mnist-escnn` at `c5a3839`. It remains evidence, not the active recipe:

- [Earlier planar workflows](docs/legacy-mnist-workflows.md) and [job catalog](docs/legacy-jobs.md).
- [Spherical MNIST](experiments/spherical_mnist/README.md).
- [QM9 / Platonic Transformers](experiments/qm9/README.md).
- [Official ZipIt provenance and audit limitations](patches/zipit/README.md).

The original `main.py` commands remain available for these historical protocols.
The focused new workflow is `python -m experiments.mnist.study`.

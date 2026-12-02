# Paper status

The [December paper evaluation plan](docs/paper-evaluation-plan.md) defines
the seven settings and five-pair protocol. Completed official test runs are
in `results/standing_test_20261202_mawGCC/` for CIFAR-10 and PathMNIST and in
`results/modelnet40_test_20261202_pNLFN5/` for ModelNet40. These are pilot
results for the proposed width screen. The current CLI and layout are in
[README.md](README.md).

## November 24 campaign record

The paper studies finite-group equivariant merging of independently trained
separate-task models, with group-closed regular maps, optional reconstruction
fitting, and transport through residual networks. Mathematical drafts and proofs
are in the local manuscript; experimental sections are still being selected.

All numbers below are development-validation results on a fixed CIFAR-10 split,
with five independent source pairs and six shared residual blocks. They describe
initialization variability, not uncertainty across dataset splits. No reserved
CIFAR test results have been produced by these studies.

## Main comparison selected for presentation

Scalar Ward is excluded from the main table at the author's request. Its code,
results and protocol remain available as supporting matcher controls. Figures
and reports must preserve equally fitted scalar ZipIt as the primary fitted
comparison; do not imply that accuracy gains over unfitted ZipIt isolate symmetry.

| Method | C4 joint accuracy (%) | C4 GFLOPs | D4 joint accuracy (%) | D4 GFLOPs |
|---|---:|---:|---:|---:|
| Original scalar ZipIt | 59.11 ± 1.84 | 2.811 | 60.29 ± 3.92 | 5.633 |
| Scalar ZipIt + fitting | 68.63 ± 1.40 | 2.811 | 70.44 ± 2.60 | 5.633 |
| Equivariant, unfitted | 58.48 ± 3.57 | 2.811 | 51.38 ± 4.67 | 5.633 |
| Equivariant + fitting | 67.05 ± 1.38 | 2.811 | 64.98 ± 3.15 | 5.633 |

Mean ± sample SD. GFLOPs are measured for one image/one forward pass of the
exported model, including executed shortcut/channel-map convolution and matmul
operations. The counter uses two FLOPs per multiply-add; elementwise operations,
normalization, and data processing are excluded. These are not wall-clock timings
or the cost of evaluating all group-transformed views. Both task heads are included.

Exact merged counts: C4 2,811,344,448 FLOPs; parameter-matched D4 5,632,951,088.
The corresponding unmerged pair costs approximately 5.452 and 10.923 GFLOPs.
All four methods have the same measured arithmetic cost within each architecture.
Native learned parameters/source are 1,390,397 (C4) and 1,394,226 (D4): native
parameter matching does not match channels, exported parameter counts or FLOPs.
C4 evaluation uses four rotations; D4 uses eight rotations/reflections. Compare
methods within each column, not raw accuracy across distinct evaluation groups.

## Evidence retained at original paths

| Evidence | Artifact root |
|---|---|
| C4 five-pair fitted/scalar comparison | `results/width4_replication_20261111T165355Z/summary/` |
| C4 same-partition unfitted/fitted check | `results/unfitted_check_20261112T113021Z/summary/` |
| C4 width scaling | `results/cifar10_width_launch_20261109T165619Z/summary/` |
| C4 fixed-source target compression | `results/target_width_retry_20261111T165138Z/summary/` |
| D4 matching C4 scalar widths | `results/d4_residual_launch_20261119T173824Z/summary/` |
| D4 approximately matching C4 native parameters | `results/d4_parammatch_launch_20261120T090307Z/summary/` |
| Ordinary ResNet fitting pilot | `results/ordinary_resnet_launch_20261111T082842Z/merge_summary/` |

C4 fitting gain: +8.57 pp joint accuracy; D4 parameter-matched gain: +13.60 pp.
All five pairs improve in both cohorts. Fitted equivariant models still trail
fitted unconstrained controls, particularly for D4. Strict structured symmetry,
transport and reload checks passed; automatic scalar duplicate-matching diagnostic
failures remain recorded in the detailed reports and are not hidden exclusions.

Sources, predictions, statistics, calibration IDs, manifests, code snapshots and
verification receipts for these studies remain untouched. Staged MNIST/Fashion
and earlier residual diagnostics are also retained because active workflows or
supporting comparisons depend on them.

## Next decisions

First select the supervisor/paper experiment protocol: main comparison, paired
fitting ablation, symmetry checks, and capacity/compression plots. Existing
fixed-source target-width results use two pairs and should be labeled exploratory.
Any larger-model study should specify source parameter budget, architecture/depth,
exported inference FLOPs, and calibration budget. The current six-block sources
have fewer native parameters than the ordinary ZipIt ResNet20×4 reference, but
are not uniformly smaller in scalar width or exported compute. No larger-model
training or new experiment launch is part of the repository cleanup.

The latest user-supplied manuscript is `Equivariant_ZipIt.pdf`; local
`overleaf/iclr2027/` sources may lag online revisions. Theoretical guarantees are
local reconstruction and symmetry statements, not classification guarantees.

## Repository cleanup

The November 24 cleanup retired the legacy CLI, QM9 and spherical workflows,
and historical launchers. The December 2 cleanup permanently removed
superseded artifacts and redundant archives. The remaining
`archive/20261124_repository_cleanup/` material records historical moves and
preserves older manuscript sources and research evidence.

Keep `.migration-roots.json`: current C4 manifests still reference former
absolute checkpoint paths. Runtime path resolution and its focused regression
check remain active even though transfer packaging is retired.

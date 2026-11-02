# Project status

Updated 2026-11-02. Specification: [project brief](EQUIVARIANT_MERGING_BRIEF.md).
Detailed stage gates and qualifications: [research plan](docs/research-plan.md).

## Current objective

Compare group-aware and scalar merging on independently initialized,
separate-task small C4 CNNs, then add residual connections and eventually attention. Isolate one source
of error at a time. Equivariance, function preservation, performance retention
and actual compactness are separate checks.

## Active stages

| Stage | Deliverable | State |
|---|---|---|
| 1A: native small CNN | Two same-task seeds; sources/ensemble/plain/field-aligned averages; persistent coefficients and correctness gates | Implemented; CPU smoke verified |
| 1A: source convergence | Quarter-width disjoint-digit sources, independent seeds 0/10000 | Completed: selected validation A 99.68%, B 96.64% |
| 1B: structured CNN compression | Official scalar, custom scalar, phase-blind and group-aware; 2/4/6 shared convolutions | Completed, one pair: best group-aware mean 91.12% at depth 2; deeper sharing remains lossy |
| 2: C4 Wide ResNet | Author CIFAR recipe adaptation; residual maps and mixed field types | Upstream sources inspected; execution gated |
| 3: residual separate tasks | Extend beyond the current disjoint-MNIST study | Later |
| 4: Platonic Transformers | A useful shared nonlinear operator, then attention | Deferred; prior evidence retained |

## What the new smoke establishes

The first CPU run trained two 17,606-parameter models on 512 MNIST training
images for two epochs, with 128 validation images evaluated at all four C4
rotations. This is an execution test; its near-chance accuracy cannot support
claims about merge quality. The pipeline reports all five baseline roles under
original/averaged and reset BN policies (ten rows).

Native coefficient transport produces the intended expanded filters. Known and
selected whole-field permutations preserve source predictions. Explicit
M=1/2[I,P], U=[I;P^T] maps satisfy their shape, pseudoinverse and intertwining
checks. Self-averaging, strict checkpoint reload and train/eval cache transitions
are checked separately. Hidden errors are measured at all six blocks, alongside
output invariance. No held-out test evaluation or gradient-based merge fitting
is performed.

The smoke artifacts are local, ignored outputs under `results/stage1/`; commands
and configs are tracked. Every new run writes a report, JSON/CSV, split and
calibration indices, source hashes and implementation hashes. See the
[README](README.md) for reproduction commands and the
[smoke verification record](docs/stage1-smoke.md) for measured errors and scores.

## Earlier findings that constrain the plan

These results use older protocols and are not interchangeable with the new
smoke. They motivate the staged experiment rather than replace its controls.

| Setting | Finding | Practical implication |
|---|---|---|
| Planar group CNNs, five independent seed pairs | Prior C4 study: phase-blind whole-field 65.3 +/- 8.5% versus group-aware 83.2 +/- 3.2%; D4: 62.0 +/- 10.6% versus 78.2 +/- 3.9% | Preserve this positive evidence; re-establish matcher and native-parameter controls in the new protocol |
| Spherical MNIST | Official greedy matching initially failed automatic duplicate recovery on inactive post-ReLU coordinates; a documented data-only score fallback passed recovery controls | Inspect degenerate statistics and selected pairs before blaming architecture or equivariance |
| Platonic Transformer matching audit | No-shift custom and official matching differed at beta=0.125; observed beta=1 field statistics agreed, but synthetic examples still differed | Do not label the custom matcher an exact official ZipIt baseline |
| Platonic Transformer, one post-attention interface | Equivariant PCA at 768 -> 384 coordinates: alpha/mu MAE 0.108925/0.023823 versus sources 0.107499/0.023791; both source computations retained | Whole-field clustering was overly restrictive here; good local compression does not yet give a compact network |
| Platonic Transformer, actual shared first FFN | Distilled alpha/mu MAE 0.363619/0.074486; total parameters fell 3.91%, with no measured latency improvement | The nonlinear operator replacement remains unresolved; isolate it before combining with attention |

Prior evidence and protocol details remain in
[planar workflows](docs/legacy-mnist-workflows.md),
[spherical MNIST](experiments/spherical_mnist/README.md), and
[QM9](experiments/qm9/README.md). Transformer artifact jobs:
`28632155` (matcher audit), `28712699` (local subspace),
`28715427` (first-block projections), `28717614` (shared FFN).
Three property-pair results reuse three seed-0 checkpoints; they are not
independent seed replicates.

## Five-pair replication in progress

Eight additional models are scheduled for pairs (1,10001), (2,10002),
(3,10003), (4,10004), supplementing the existing (0,10000) pair. All settings
are frozen. Training: `28822816`; dependent merge array: `28822946`;
dependent CPU aggregation: `28822951`. Five-pair results will appear under
`results/stage1/disjoint_c4/merging_5pairs/`, including means, sample SDs,
paired differences and separate summaries of the four new pairs. Original
pair-zero files are read for aggregation and remain unchanged.

## Original separate-task result and next decision

Completed jobs `28821419` (training) and `28821625` (merging). At matched
alpha=0.3/beta=1, mean task accuracies for 2/4/6 shared convolutions are:

| Method | 2 shared | 4 shared | 6 shared |
|---|---:|---:|---:|
| Official scalar-matcher ZipIt | 89.37% | 69.25% | 45.16% |
| Phase-blind fields | 74.10% | 59.26% | 37.02% |
| Group-aware ZipIt | 91.12% | 64.10% | 41.46% |

The two-convolution group-aware candidate retains A 94.12% / B 88.12% with
73.82% joint accuracy and invariance MSE 1.08e-12. The unmerged, equivalently
BN-recalibrated pair has 97.96% task mean / 88.64% joint. All 24 official
automatic duplicate reconstruction fixtures passed. Full details and scope:
[separate-task CNN findings](docs/disjoint-cnn-findings.md).

One validation pair establishes useful partial merging, not a robust ranking
across seeds. The requested four additional pairs are now scheduled with the
same full comparison; inspect their aggregated results before localizing the
loss at later interfaces. The same-task convergence pilot remains configured but
unlaunched; the user prioritized separate tasks within the small-CNN stage.

For the WRN, inspect/port the actual CIFAR training recipe before running it.
The verified author API supports N=4, f=False, r=0, but its last block uses
trivial fields. Residual and regular-to-trivial coordinate transport need
their own exact controls. The plan file is deliberately not executable.

## Repository state

Work continues on local `main`, fast-forwarded from the previous main to the
existing `mnist-escnn` history before adding this setup. `mnist-escnn` remains
at `c5a3839` as the previous research snapshot. Existing code, ignored result
directories, dependencies and manuscript paths are preserved. No remote push
or large Slurm training sweep is part of this setup.

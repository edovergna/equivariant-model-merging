# Project status

Updated 2026-11-03. Specification: [project brief](EQUIVARIANT_MERGING_BRIEF.md).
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
| 1A: source convergence | Ten quarter-width disjoint-digit sources, five independent pairs | Completed: recalibrated A 99.44 +/- 0.14%, B 96.32 +/- 0.40% |
| 1B: structured CNN compression | Official scalar, custom scalar, phase-blind and group-aware; 2/4/6 shared convolutions | Completed five pairs: depth 2/beta 1 group-aware 80.56 +/- 9.53%, scalar 84.80 +/- 3.26%; group-aware does not reliably beat scalar |
| 1B: reconstruction variants | Same Ward-style rule, regular or mixed output orbits; 2/4/6 shared convolutions | Completed five pairs: regular 83.19/62.25/45.91%, mixed 83.79/59.24/44.53%; equivariance preserved |
| 1C: independent data validation | Same C4 CNN on disjoint Fashion-MNIST classes, frozen rules and ten new initializations | Completed: depth-two scalar 64.92%, regular reconstruction 67.13%, mixed 69.15%; all 120 duplicate fixtures pass |
| 1D: noncommutative group | D4 Fashion-MNIST, matched scalar widths and current reconstruction rule | Implemented; 23 task/orbit tests and CPU preflight pass; GPU-gated pipeline submitted below |
| 2: C4 Wide ResNet | Author CIFAR recipe adaptation; residual maps and mixed field types | Upstream sources inspected; execution gated |
| 3: residual separate tasks | Extend beyond the current disjoint-MNIST study | Later |
| 4: Platonic Transformers | A useful shared nonlinear operator, then attention | Deferred; prior evidence retained |

## D4 extension and meeting explanation

The user authorized D4 Fashion-MNIST on 2026-11-03. Source fields are
3/6/6/12/12/8 with eight components, matching the C4 convolution channel
widths. Five fresh pairs, the class split and training/matching recipe are
prespecified. The matcher now enforces every D4 action; budget lookahead
tracks stabilizer types, and normalization uses actual induced orbits.
Twenty-three task/orbit tests pass, including reflection-sensitive failure
cases, all group products and mixed-orbit shared networks at all depths.
CPU preflight also recovered native/identity predictions under every action
and exactly recovered the old C4 maps on a frozen comparison fixture.

A GPU smoke gates full training: **28862912 → 28862918 → 28862920**, followed
by CPU summary **28862922** and GPU timing **28862924**. All submissions were
accepted and file hashes match frozen commit `60c3683`. Submission receipt:
`results/stage1/fashion_d4/submission.json`. No D4 accuracy or timing result
is claimed before completion, and no ongoing job monitoring is performed.
See [the protocol](docs/fashion-d4.md)
and [the detailed meeting explanation](docs/orbit-merging-explained.md).

## Fashion-MNIST validation

Authorized 2026-11-03. The existing runner and Slurm script now support a
separate Fashion-MNIST root, with ten new specialists, five seed pairs and
2/4/6 shared convolutions. Dataset identity is explicit in source and merge
metadata; missing selection retains the MNIST default. Matching rules and
hyperparameters are frozen. Full specification and outputs:
[Fashion-MNIST protocol](docs/fashion-cnn.md).

The task/orbit tests and legacy split regression passed. A real one-epoch
end-to-end smoke trained both tasks, evaluated all old controls and six
reconstruction models, and produced the joined table. This establishes
execution only: automatic greedy duplicate recovery passed 20/24 smoke
fixtures, with failures retained separately, not counted as passed controls.
The full run repeats that audit and exposes failures in its summary.
All submissions were accepted: training array `28853006` (ten models,
maximum four concurrent GPUs), comparison array `28853008` (five pairs,
after successful training), CPU summary `28853009` (after comparisons).
The 31-epoch recipe and matching functions were frozen at commit `5300548`.
Submission metadata: `results/stage1/fashion_c4/submission.json`.
All jobs completed. The joined table is
`results/stage1/fashion_c4/summary/comparison.md` (185 rows underlying it).
At 2/4/6 shared convolutions, scalar task means are 64.92/48.15/37.30%,
regular reconstruction 67.13/47.98/35.74%, and mixed reconstruction
69.15/46.60/34.89%. Unmerged reset-BN sources average 93.76% task accuracy.
Mixed's shallow average gain is uneven (2/5 wins); a consistent advantage
is not established. Reconstruction output invariance MSE stays below 4.60e-12
and hidden relative RMS below 9.47e-7. All 120 trained-source automatic
duplicate fixtures passed. Fifty main result rows were verified from saved
predictions and aggregate sample SDs checked separately. Full interpretation
is in [the Fashion findings](docs/fashion-cnn.md). No new jobs are launched;
all scores remain validation results.

## Inference cost

The CPU operation count on saved Fashion-MNIST pair-0 models is complete,
with prediction recovery verified. Native and exported unmerged pairs use
253.5646 convolution/matmul MFLOPs per image for both outputs. Sharing
2/4/6 convolutions gives 215.6890/157.0474/126.7882 MFLOPs: reductions of
14.94/38.06/50.00%. Scalar and both reconstruction variants have equal counts.
With a known task and only one suffix/head evaluated, every depth uses
126.7823 MFLOPs, equal to one original specialist. FLOP savings therefore
depend on the workload. BN, activations, reductions and copying are excluded
from the arithmetic count, but included in the latency measurement.

GPU timing job `28854845` is submitted (one A100, no training), testing all
five pairs, joint/known-task inference, batch sizes 1/64, 10 warmups and
three rounds of 50 forwards. Eleven task/cost tests passed, including an
analytic grouped-convolution count and known-task route equivalence. Protocol
and measured rows will be under
`results/stage1/fashion_c4/inference_cost/gpu_28854845/`; CPU counts are in
`inference_cost/flops_pair0/`. No latency speedup is claimed before completion.
No ongoing monitoring is performed. Standard accuracy/sharing trade-offs
should be assessed relative to scalar ZipIt at matching cost, rather than
presented as an equivariant-specific defect.

## D4 validation submitted

The current reconstruction matcher and shared-network adapter now support
actual D4 rotations/reflections. CPU verification passed 12 task and 11 orbit
tests, native/identity recovery at 2/4/6 layers, every induced group product,
and a pre-extension C4 map regression. Mixed-orbit normalization uses all
D4 matrices; budget feasibility distinguishes stabilizer-conjugacy types.

The gated pipeline is submitted: smoke `28862912` → ten source trainings
`28862918` → five pair comparisons `28862920` → summary `28862922` and runtime
benchmark `28862924`. Configuration uses the same Fashion-MNIST tasks and
scalar convolution widths as C4, with 3/6/6/12/12/8 regular D4 fields. No D4
performance result is claimed yet. Source/merge protocol and submission IDs:
[the D4 study](docs/fashion-d4.md). Meeting explanation, including maps,
objective, proof, nonlinear operations and differences from prior methods:
[the method walkthrough](docs/orbit-merging-explained.md). No job polling
is performed after launch.

## Report update

The [local report](overleaf/main.pdf) now starts with the staged plan, links
each current map construction to the theorem, and summarizes the selected-pair
diagnostic and five-pair depth curve with task-aware/joint metrics. A short
proposition proves intertwining and pseudoinverse identities for group-closed
coordinate partitions. Earlier planar figures and brainstorming are retained
as historical appendices; transformer proposals are explicitly deferred.
No connected Overleaf session was available, so this is a local LaTeX/PDF
update. The PDF compiles with resolved references/citations and no overfull
boxes. All 30 reconstruction-model task and joint accuracies were independently
recomputed from saved predictions; the receipt is
`results/stage1/disjoint_c4/orbit_depths/report_verification.json`.
An uploadable source bundle is [here](overleaf/equivariant_merging_sources.zip).
Proposed validation and its scope: [research plan](docs/research-plan.md).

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

## Completed five-pair replication

All eight new source trainings, four comparisons and CPU aggregation completed
successfully. Across five non-overlapping source pairs, the original advantage
over the strongest scalar condition did not replicate. At fixed alpha=0.3,
beta=1.0, means +/- sample SD of task-aware mean accuracy are:

| Shared convolutions | Official scalar matcher | Phase-blind fields | Group-aware |
|---|---:|---:|---:|
| 2/6 | 84.80 +/- 3.26% | 66.40 +/- 9.87% | 80.56 +/- 9.53% |
| 4/6 | 59.77 +/- 6.31% | 46.89 +/- 13.18% | 58.43 +/- 4.45% |
| 6/6 | 40.80 +/- 6.84% | 34.68 +/- 3.65% | 38.47 +/- 5.95% |

For two shared convolutions, group-aware wins over scalar in 1/5 pairs. Its
paired difference is -4.24 +/- 6.48 percentage points; on the four new pairs
alone the mean difference is -5.74 points. Group-aware beats phase-blind fields
in all five pairs, with a paired gain of +14.15 +/- 11.37 points. This supports
the usefulness of right-regular alignment within the whole-field restriction,
but does not establish an advantage over scalar ZipIt. At beta=0.125, its
depth-two advantage over scalar is only +0.72 +/- 3.28 points (3/5 wins).

The unmerged, equivalently recalibrated sources average 97.88 +/- 0.18% task
accuracy. At depth two/beta one, group-aware retains task A 90.02% and task B
71.09%, versus scalar 89.21% / 80.39%. Its joint accuracy is 62.97 +/- 10.24%,
versus scalar 65.83 +/- 4.70%. Both retain useful partial-merge performance;
neither retains the source performance under deeper sharing.

The largest loss is pair 1: group-aware 65.46% versus scalar 80.38% task mean;
on task B it drops to 55.52%, versus scalar 78.49%. Training quality is stable
across seeds, so a useful next diagnostic is to localize representation loss
at each of the first two convolution interfaces for this pair. No additional
experiment is launched as part of this results check.

All 120 automatic duplicate-reconstruction fixtures passed. All aggregate
means/SDs and the saved predictions for the 15 main depth-two/beta-one
candidates (three methods x five pairs) were independently verified. There are
155 total validation result rows and ten unique source checkpoints.

Artifacts: `results/stage1/disjoint_c4/merging_5pairs/report.md`, `summary.csv`,
`summary.json`, and `paired_differences.json`. The initial pair below remains
a historical result; it should not be presented as the replicated conclusion.

## Frozen reconstruction variants: replication and depth sweep

All five depth-two pairs have completed. Mean task accuracy is 83.19 +/- 3.08%
for reconstruction matching with regular fields and 83.79 +/- 4.90% for mixed
orbits, versus 84.80 +/- 3.26% for the official scalar matcher. Both new variants
retain invariance MSE below 2e-12. The chosen weak-pair improvement does not
establish a consistent advantage over scalar across seeds.

The depth sweep completed successfully in array `28834624` (all five tasks).
All 20 new checkpoints passed strict reload. Task-aware validation accuracy,
mean +/- sample SD over five source pairs:

| Shared convolutions | Official scalar (beta=1) | Reconstruction, regular fields | Reconstruction, mixed orbits |
|---|---:|---:|---:|
| 2/6 | 84.80 +/- 3.26% | 83.19 +/- 3.08% | 83.79 +/- 4.90% |
| 4/6 | 59.77 +/- 6.31% | 62.25 +/- 3.89% | 59.24 +/- 4.90% |
| 6/6 | 40.80 +/- 6.84% | 45.91 +/- 3.95% | 44.53 +/- 6.10% |

Regular reconstruction matching improves the aggregate mean over scalar by
2.48 points at depth four and 5.11 at depth six, but deeper sharing remains
substantially lossy. Mixed orbits do not improve the deeper means over regular
fields. Both reconstruction variants preserve symmetry: maximum output
invariance MSE is 2.67e-12 and hidden equivariance relative RMS is below 8.50e-7.
These are validation/development results, including the pair used to develop
the matching rule; they do not establish a general ranking of methods.

The exact first two maps were reused from completed shallow runs. Sources,
calibration data, normalization policy and task readouts were unchanged. At
depth six all convolution layers are shared, with exact copying before source
group pooling/readouts. No source models were retrained and no new jobs are
launched. Artifacts: `results/stage1/disjoint_c4/orbit_depths/report.md`,
`summary.json`, and `pair_<id>/`. Expanded dense storage still does not imply
parameter savings relative to native equivariant source models.

## Completed weakest-pair constraint investigation

Job `28824350` completed on pair 1 (seeds 1/10001), with 25 validated result
rows and exact recovery of the original depth-two accuracies. Mean task
accuracy of the actual two-convolution shared prefix is:

| Construction | Mean task accuracy | Invariance MSE |
|---|---:|---:|
| Official scalar matcher | 80.38% | 1.82e-1 |
| Current group-aware matcher | 65.46% | 2.75e-12 |
| Reconstruction matcher, regular fields | 85.06% | 1.01e-12 |
| Same reconstruction matcher, mixed 1/2/4-component orbits | 86.36% | 1.20e-12 |

Most of the gain comes from changing the matching objective/greedy rule;
relaxing the regular-field output constraint adds 1.30 points on this pair.
Both new candidates remain equivariant with orbit-compatible normalization.
The old compression maps already fall to 68.54% when composed while retaining
both source operators; actual sharing then gives 65.46%. The issue therefore
appears before operator fusion alone. Full theory, cluster audit, controlled
comparison, source-retention scope and caveats:
[weakest-pair constraint audit](docs/weak-pair-constraints.md).

This chosen-pair result is exploratory. Frozen-rule replication and the
depth sweep have now completed as recorded above. Neither supersedes the
five-pair statistics for the previous matcher; the constructions are distinct.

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
across seeds. The four additional pairs have completed; the aggregate results above
supersede the initial apparent group-aware advantage over scalar. The next diagnostic should
localize the loss in the weaker group-aware pairs. The same-task convergence pilot remains configured but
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

The first depth-sweep array `28833318` failed before evaluation because the
restricted loader rejected NumPy scalars in cached map metadata. The loader now
accepts the specific legacy scalar types locally and normalizes metadata to
Python values; new maps save plain float metadata. Six regression tests and
loading all five actual reference-map files passed. The sweep is resubmitted
with the matching rules, cached matrices and source checkpoints unchanged.

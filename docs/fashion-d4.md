# D4 Fashion-MNIST validation

Requested 2026-11-03. This tests the current reconstruction method on a
noncommutative group, using the same dataset and separate-task protocol as
the C4 study. Older D4 experiments used the previous matching rule and are
historical evidence, not validation of this extension.

The expanded **15-pair confirmation and scalar Ward control are complete**.
At depth two, official/scalar Ward/regular Ward/mixed Ward task means are
72.53/75.16/66.25/72.70%. Mixed retains symmetry, but its initial average
advantage over official ZipIt did not replicate on the new ten pairs.
See [the confirmation findings](d4-confirmation.md) for paired intervals,
new-cohort results and all three depths. The original five-pair results and
runtime measurements below are preserved with their original scope.

## Initial five-pair results — 2026-11-03

All jobs completed: GPU smoke, ten source trainings, five pair comparisons,
CPU summary and A100 latency measurement. The matching objective was frozen.
Task-aware validation accuracy, mean +/- sample SD over five source pairs:

| Shared convolutions | Official scalar (beta=1) | Regular reconstruction | Mixed reconstruction |
|---|---:|---:|---:|
| 2/6 | 69.81 +/- 5.97% | 64.16 +/- 7.71% | 73.33 +/- 4.67% |
| 4/6 | 47.02 +/- 3.69% | 42.54 +/- 6.17% | 49.92 +/- 8.19% |
| 6/6 | 41.72 +/- 2.81% | 36.84 +/- 7.39% | 40.70 +/- 7.59% |

After common BN reset, the unmerged pair gives 93.22 +/- 0.34% task mean,
with A/B 90.74/95.70% and joint 75.49 +/- 1.88%. At depth two, mixed A/B
accuracies are 69.66/76.99%, versus scalar 66.82/72.81%. Mixed joint accuracy
is 50.75 +/- 6.78%, versus scalar 48.91 +/- 5.49%.

Mixed reconstruction improves over scalar by +3.51 points at depth two
(4/5 wins), +2.91 at depth four (3/5), and -1.02 at depth six (2/5).
It also exceeds regular reconstruction by 9.17 points at depth two, with the
same objective and scalar width. The output-family restriction matters in
this setting; five pairs do not establish universal superiority. The older
phase-aware whole-field method gives 65.97/44.49/38.41% across depths;
phase-blind fields give 49.99/32.44/22.75%.

Both reconstruction variants preserve output invariance (maximum MSE
3.63e-12) and hidden equivariance (maximum relative RMS 1.02e-6).
Scalar maximum invariance MSE reaches 0.12/0.17/0.44 across depths.
All 120/120 automatic duplicate fixtures pass on the trained sources.
All 30 reconstruction checkpoints pass strict reload and physically share
all listed prefix convolutions. All scores remain validation-only. Fifty primary accuracy rows were independently
verified from saved predictions; both 330-row runtime tables passed consistency
checks. Receipt: `summary/verification.json`.
Main table: `results/stage1/fashion_d4/summary/comparison.md`.

## Measured inference cost

A100, resident FP32 inputs, TF32 disabled, eager execution; median of three
50-forward rounds per model, then mean over five pairs. Both task outputs,
batch size 64:

| Construction | Shared convs | Conv/matmul MFLOPs/image | Batch latency (ms) |
|---|---:|---:|---:|
| Native escnn source pair | 0 | 253.56 | 5.224 |
| Equivalent exported source pair | 0 | 253.56 | 2.199 |
| Scalar ZipIt | 2 | 215.69 | 1.882 |
| Regular reconstruction | 2 | 215.69 | 2.673 |
| Mixed reconstruction | 2 | 215.69 | 2.870 |
| Scalar ZipIt | 6 | 126.79 | 1.203 |
| Regular reconstruction | 6 | 126.79 | 1.827 |
| Mixed reconstruction | 6 | 126.79 | 2.489 |

At depth two, mixed is 1.82x faster than native sources but 30.5% slower than
the mathematically equivalent exported pair and 52.5% slower than scalar.
Thus much of the native-relative benefit comes from export, and lower
convolution FLOPs do not establish a practical speedup from this merge.
Normalization/indexing/copy overhead is an implementation target; a profiler
is needed to attribute the measured gap. Full-depth regular reconstruction
is faster than the exported pair, while mixed still is not.

Known-task routes retain the same convolution arithmetic as one specialist.
For example, depth-two mixed task-A latency is 1.743 ms versus native 2.608 ms
and exported 1.099 ms. This is the same export-versus-merging distinction.
Complete runtime table: `inference_cost/gpu_28862924/report.md` under the D4 root.
The C4 cost experiment also completed and shows the same qualitative overhead.
No new jobs are launched during this results check.

## Frozen setup

- D4 consists of four quarter-turn rotations and four reflections. Training
  applies one uniformly sampled exact grid action per image; evaluation and
  calibration enumerate all eight. Group multiplication is the actual D4
  table, not cyclic shifts of eight coordinates.
- Same Fashion-MNIST class IDs 0–4/5–9, stratified 55k/5k split (seed 20261001),
  31-epoch Adam recipe, batch size 64 and original task-specific readouts.
  Five fresh source pairs use A seeds 0–4 and B seeds 10000–10004.
- Field counts are 3,6,6,12,12,8 with eight components each. This matches
  the C4 source scalar widths 24,48,48,96,96,64. Native parameter counts and
  pooled readout widths can differ and are reported separately. This controls
  convolution width rather than silently doubling model size with group order.
- Same 1,024 balanced training images for matching, 4,096 for forward-only
  BN reset, source-activation sampling and fixed half-width interface budgets.
- Official scalar and old whole-field controls retain alpha=.3, primary
  beta=1 and secondary beta=.125. Both frozen Ward-style reconstruction
  variants use the same standardized objective and no alpha/beta penalties.
  Shared prefixes contain 2/4/6 convolutions, physically replacing both source
  prefixes. Original readouts remain separate.
- Regular reconstruction requires eight-coordinate output orbits. Mixed
  reconstruction permits 1/2/4/8-coordinate orbits carrying the actual
  induced D4 action. This does not reduce the input symmetry group.
- All scores are validation scores; held-out test images remain unevaluated.
  Accuracy, symmetry, expanded/native storage, FLOPs and measured latency are
  separate quantities. Compare accuracy retention with scalar at matched cost.

Config: `configs/mnist/stage1_fashion_d4_5pairs.json`. Only group and width
scale differ from the frozen Fashion-MNIST C4 config. No new matching score
is tuned on D4 results.

## Group-general implementation

The existing task runner, matcher, finite-group helpers and Slurm script are
extended. Source statistics, right-regular field correlations, native checks,
shared convolutions, suffix decoders, normalization, group pooling and model
evaluation all use the configured group order/action.

Group-closed identifications give the induced output permutation action.
For D4 the code checks every group element and uses all action matrices when
finding normalization orbits. One rotation generator is insufficient.
Reachability tracks stabilizer-conjugacy types G/H: equal-dimensional output
orbits need not be isomorphic. The finite lookahead quotients individual
orbits or merges two into a common quotient, without changing the greedy
reconstruction score.

C4 checkpoints keep their original action-buffer layout and defaults. A
pre-extension C4 matcher comparison recovered identical maps on a fixed
calibration-statistics fixture. Existing source/result artifacts are preserved.

## Verification and queued pipeline

CPU preflight verified all-eight-action native and identity-merge recovery at
depths 2/4/6, including suffix pooling boundaries. Matcher tests check the
intertwining/pseudoinverse identities and every D4 group product. A partition
that respects rotations but violates reflections is rejected. Mixed coset
prefix/full-backbone networks are tested under all eight spatial/fiber actions.
Subgroup quotient ranks and right-action correlation statistics are checked.
The 192-coordinate matcher took about eight seconds per variant in the CPU
preflight; this is execution evidence, not predictive-performance evidence.

The submitted pipeline first runs a GPU end-to-end smoke (tiny one-epoch
sources, all old baselines, six reconstruction candidates and joined report).
Full source training depends on that job succeeding. Automatic greedy
duplicate recovery is recorded separately and is not implied by smoke
completion. All full-source comparisons rerun that diagnostic.

The dependency chain then trains ten sources, evaluates five pairs, produces
the combined accuracy/symmetry table, and measures both-head/known-task
latency at batch sizes 1/64. Invalid dependencies cancel downstream jobs.
No manual handoff or job polling is required. Output root:
`results/stage1/fashion_d4/`; job IDs and frozen hashes are in `submission.json`.

Accepted submissions from frozen code commit `60c3683`: GPU smoke **28862912**,
ten-source training array **28862918**, five-pair comparison array **28862920**,
CPU summary **28862922**, and saved-checkpoint timing **28862924**.
Submission hashes match the committed implementation. Full training depends
on GPU smoke success; summary and timing depend on successful comparisons.
All these jobs completed; predictive and runtime results are reported above.

For the meeting, see [the complete method explanation](orbit-merging-explained.md).

## Accepted submissions

Frozen code: `60c3683`. GPU end-to-end smoke **28862912** gates ten-source
training array **28862918**, followed by five-pair comparisons **28862920**.
CPU summary **28862922** and latency benchmark **28862924** depend on successful
comparisons. Submission receipt: `results/stage1/fashion_d4/submission.json`.
All submissions completed successfully; the measured findings are above.
No further jobs are submitted during the results check.

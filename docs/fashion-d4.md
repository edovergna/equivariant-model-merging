# D4 Fashion-MNIST validation

Requested 2026-11-03. This tests the current reconstruction method on a
noncommutative group, using the same dataset and separate-task protocol as
the C4 study. Older D4 experiments used the previous matching rule and are
historical evidence, not validation of this extension.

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
No D4 predictive or runtime result is claimed yet.

For the meeting, see [the complete method explanation](orbit-merging-explained.md).

## Accepted submissions

Frozen code: `60c3683`. GPU end-to-end smoke **28862912** gates ten-source
training array **28862918**, followed by five-pair comparisons **28862920**.
CPU summary **28862922** and latency benchmark **28862924** depend on successful
comparisons. Submission receipt: `results/stage1/fashion_d4/submission.json`.
These are submitted jobs, not completed performance results. No polling is
performed after submission.

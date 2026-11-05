# Fixed-action reconstruction fitting — 2026-11-04

The objective is useful separate-task accuracy comparable to ZipIt with
equivariance retained. This experiment tests whether hard clusters and equal
averaging discard avoidable information, keeping the current mixed output
representations and widths fixed. It uses all fifteen existing D4
Fashion-MNIST source pairs; no source training is performed.

## Completed results — 2026-11-05

Corrected gate 28893678, all fourteen tasks of 28893681 and summary 28893683
completed successfully. Fifteen independent source pairs, two physically
shared convolutions, validation-only accuracy:

| Method | Task A | Task B | Task mean +/- sample SD | Joint accuracy |
|---|---:|---:|---:|---:|
| Original scalar ZipIt | 68.15% | 76.91% | 72.53 +/- 5.09% | 51.26% |
| Scalar Ward | 73.04% | 77.28% | 75.16 +/- 4.51% | 52.72% |
| Equal-average mixed control | 69.12% | 76.27% | 72.70 +/- 7.01% | 50.87% |
| Half fitted decoder | 78.11% | 83.84% | 80.97 +/- 3.72% | 59.61% |
| Full fitted decoder | 80.49% | 86.69% | 83.59 +/- 3.02% | 62.51% |
| Unmerged source pair, common BN reset | 90.46% | 95.67% | 93.06 +/- 0.49% | 74.67% |

Full-minus-equal task mean is +10.89 percentage points, paired Student-t
95% CI [7.39, 14.40], with 15/15 wins. Half-minus-equal is +8.28 points,
CI [5.85, 10.71], also 15/15 wins. Both variants improve each individual
task on every pair. Full exceeds original scalar ZipIt in 15/15 pairs
(mean +11.06 points), and scalar Ward in 14/15 (mean +8.43 points).
These intervals describe seed variation on the same fixed split, not
uncertainty over new datasets. The protocol was fixed before these fitted
validation scores; no tuning or selection between strengths was performed.

Full-fit output invariance MSE is at most 2.26e-12; half-fit at most 3.51e-12.
Maximum hidden equivariance relative RMS is 4.38e-7 across all 45 new/control
models. Every candidate passes strict checkpoint reload and physically
shares the prefix. The representations and scalar widths are unchanged,
and parameter counts match within each pair. The fitted U maps are absorbed
into the suffix convolutions; both original source prefix computations are
removed. No additional runtime measurement was made.

Independently recomputed all 90 comparison prediction rows over 5,000
validation images and eight group actions, including both task accuracies,
task mean, joint accuracy and invariance errors. All fifteen reproduced
equal-average controls match their previous task and joint accuracies
exactly. Aggregate means and sample SDs were checked independently. Receipt:
`fitted_maps/summary/verification.json` under the D4 study root.

This supports fitting a broader equivariant map family at a fixed output
representation: the local reconstruction improvement translates into a
substantial accuracy improvement in the actual shared nonlinear prefix.
The experiment combines dense maps with raw-moment reconstruction fitting;
it does not isolate an arbitrary weighting change alone or establish the
same gains at deeper interfaces, on other datasets, or with attention.
The objective remains useful accuracy comparable to ZipIt with equivariance
preserved. The full table is `fitted_maps/summary/report.md`.

## Fixed design

- Two shared convolutions, the primary condition from the completed study.
- Frozen mixed-Ward partitions define the output permutation actions. No
  matching decisions, output orbit types or feature widths are changed.
- Three actual shared networks per pair: reproduced equal-mean control,
  half-strength fitted decoder, full-strength fitted decoder. These choices
  are fixed before new validation predictions; no parameter sweep or stopping
  based on accuracy. The existing official scalar and scalar-Ward scores and
  unmerged sources are included in the final table.
- Exact same saved FP64 training-activation second moments, calibration IDs,
  source hashes and 4,096-image forward-only BN reset as the completed study.
- BN affine initialization comes from the frozen equal-mean maps in all
  three variants. Norm sets and tying follow the unchanged output actions.
  Running statistics are recalibrated independently by the existing policy.
- No task labels enter the regression and there is no gradient optimization.
  Existing task-balanced calibration selection is retained. All performance
  evaluation remains validation-only on the fixed split.
- No attention, residual, depth-six pooling adapter or runtime optimization
  is introduced. Dense U is absorbed into the first retained suffix convolution.

## Closed-form construction

At one interface, let U0 copy cluster values to source coordinates and let
M0 be its exact cluster-mean pseudoinverse. Set P0=U0 M0. Let Q_raw be the
uncentered calibration second moment (including means), and symmetrize it:

    Q = (1/|G|) sum_g rho_source(g) Q_raw rho_source(g)^T.

Using raw moments rather than standardized correlations aligns the objective
with deployed activations. Symmetrization makes the fitted map exactly
equivariant despite finite spatial subsampling; errors on both Q and Q_raw
are recorded separately. This is not an isolated change of weights within
the old standardized Ward objective.

Define y=M0 x and fit the source residual x-U0 y from y. With relative ridge
1e-4, lambda=1e-4 trace(M0 Q M0^T)/dim(y), floored at 1e-12, the correction is

    B = (I-P0) Q M0^T (M0 Q M0^T + lambda I)^(-1),
    U_t = U0 + t B,       M_t = U_t^dagger,       t in {0.5, 1}.

This is a general equivariant linear decoder, allowing signed, overlapping
combinations across original clusters. It is not a fitted neuron permutation
or another hard partition. M0 B=0, hence M0 U_t=I: U_t remains full column
rank and the output coordinate gauge stays anchored to the original means.
At t=0, the original M0,U0 are recovered. Fixing U0 and only fitting M would
leave the reconstruction-optimal encoder equal to M0; both maps must be
allowed to change to test a larger reconstruction subspace.

Every factor above respects the frozen source/output actions. Q commutes
with the source action, its merged Gram commutes with the output action,
and isotropic ridge preserves that property. Thus U_t intertwines the same
actions, and so does its Moore--Penrose pseudoinverse M_t. The output action
remains a permutation, supporting the existing ReLU and orbit-tied BN.

The correction minimizes

    E_Q ||x-U0 y-B y||^2 + lambda ||B||_F^2.

The zero correction is feasible, so the optimized decoder has no larger
unpenalized reconstruction error than U0. Convexity gives the same conclusion
for t in [0,1]. Orthogonal projection U_t U_t^dagger reconstructs at least as
well as the candidate U_t M0. Therefore its Q-reconstruction error cannot
exceed the baseline projection error. This guarantee concerns the chosen
calibration moment, not unseen data, raw nonsymmetrized moments or network
accuracy. The maps are still fitted on natural-source activations, not on
activations of the already merged prefix.

## Validation and outputs

Synthetic tests verify reconstruction improvement, zero-strength recovery,
identical-source recovery, the full D4 action after dense-map insertion,
unchanged BN affine initialization and strict checkpoint reload. Existing
task and orbit regressions are run before submission. A calibration-only
preflight fitted all 60 maps (15 pairs, two layers, two strengths), with
intertwiner residual below 1.95e-14 and relative Q-reconstruction error
reductions of 34.9–86.3%. No new validation predictions were evaluated in
this preflight. Receipt: `fitted_maps/calibration_preflight.json` under the
existing D4 result root.

The GPU job first runs pair 0 as an integration gate, including reproduction
of its saved equal-average accuracy. A successful gate releases pairs 1–14,
with at most four GPUs concurrently. A CPU job after all pairs writes the
table, paired differences/Student-t intervals and symmetry metrics. There is
no idle job monitoring after submission.

Per-pair outputs: `results/stage1/fashion_d4/fitted_maps/pair_<r>/`.
Final outputs: `results/stage1/fashion_d4/fitted_maps/summary/report.md` and
`summary.json`. Saved maps include the explicit frozen output actions;
protocols hash the reference maps and verify source and calibration identity.
Fitted maps, moments and old checkpoints are written to separate directories.

Reproduction uses the existing runner and job script, with
`TASK_STUDY_CONFIG=configs/mnist/stage1_fashion_d4_15pairs.json`,
`STAGE1_TASK_ROOT=results/stage1/fashion_d4`, and stages
`fit-reconstruction` / `summarize-fitted`. Submission metadata is recorded
in `results/stage1/fashion_d4/fitted_maps/submission.json`.

## Accepted submissions

Frozen code: `2d60de2`. All 30 focused tests passed.

| Stage | Job | Dependency |
|---|---|---|
| Pair-zero integration gate | 28892576 | None |
| Remaining pairs 1–14, at most four GPUs | 28892577 | Gate succeeds |
| CPU summary | 28892578 | Remaining pairs succeed |

The scheduler accepted all submissions and warned that the allocation budget
is low; jobs can be cancelled if insufficient budget remains when they start.
This is recorded as a scheduler warning, not a test or execution failure.

## Integration retry — 2026-11-04

Gate 28892576 failed after fitting and checking all maps and evaluating the
equal-average control, before saving any result row. Hidden-feature diagnostics
overwrote the reference-directory variable with a tensor. The control lookup
also needed to use the row's prefix depth rather than a nested function's
local variable. Both bookkeeping errors are fixed; fitted coefficients,
normalization policy and experimental settings are unchanged. Downstream
jobs 28892577 and 28892578 were cancelled automatically, so there are no
fitted-model accuracy results from that submission.

An integration regression now executes the complete three-candidate diagnostic
with real model construction, BN reset, hidden-action checks, checkpoint
reload and saved rows. Dataset/source lookup and evaluation metrics are
stubbed to keep this a small deterministic execution test; these are not
scientific accuracy results. All eighteen orbit tests pass.
The failed output and original submission receipt are preserved before retry.

Retry accepted from commit `17e00eb`: gate **28893678**, remaining pairs
**28893681** after the gate, summary **28893683** after the remaining pairs.
The allocation warning persists. Failed artifacts are under
`fitted_maps/failed_gate_28892576_pair_0/`; the original receipt is
`fitted_maps/submission_28892576_failed.json` and the retry is `submission.json`.

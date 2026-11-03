# Scalar reconstruction control and fixed D4 seed replication

Authorized 2026-11-03: add the scalar Ward control to the existing D4
Fashion-MNIST checkpoints, then add ten independent pairs (15 total).
Architecture, data, group, optimizer, epoch count, calibration, BN reset,
matching objectives, source selection and sharing depths remain fixed.

## Prespecified design

- Existing pairs 0–4 are reused without training or overwriting their
  baselines/reconstruction results. The new `ward_scalar` condition uses their
  exact saved FP64 activation moments, correlation matrices, calibration IDs,
  source hashes and half-width scalar budgets.
- Scalar Ward merges unrestricted coordinate clusters using the same
  standardized reconstruction increment as the group-aware variants.
  An ordinary pair removes one coordinate, so its score is simply that
  increment. It uses exact means/copies, independent scalar BN, the same
  affine weight rule, original task heads and the common training-only reset.
  Equivariance is measured, not enforced. This isolates the reconstruction
  objective from the group-compatible construction as a whole, including
  the normalization required by its induced action.
- Scalar Ward has no alpha/beta penalty. Vectorized Gram updates implement
  the exact two-cluster Ward increment. Tests compare every selected step
  against brute-force standardized reconstruction, recover active duplicates,
  and verify that an invalid group partition is allowed by this scalar control.
  Automatic duplicate audits on actual checkpoints are also recorded.
- New pairs are fixed as A seeds 5–14 and B seeds 10005–10014: twenty new
  sources, with no checkpoint reused between pairs. All pairs 0–14 are
  declared in `configs/mnist/stage1_fashion_d4_15pairs.json`; its only change
  from the five-pair config is the seed list.
- For new pairs, retain all old baselines and evaluate scalar Ward, regular
  Ward and mixed Ward at 2/4/6 shared convolutions. Each pair's methods use
  identical source activation observations and scalar feature widths.
- Primary comparisons are depth-two mixed Ward versus official scalar ZipIt
  (beta=1) and versus scalar Ward. Regular Ward is the representation-family
  control. Deeper sharing and beta=.125 are prespecified secondary conditions.
  No tuning or stopping based on intermediate accuracy/significance.
- Report both task accuracies, task-aware mean, joint accuracy, symmetry,
  duplicate/reload diagnostics and source/expanded resource counts. All
  results remain validation-only; official test images are not evaluated.
- Report all 15 pairs and pairs 5–14 separately. The latter are the new
  confirmatory cohort after selection of the primary condition. Paired
  mean differences and Student-t 95% intervals describe initialization/run
  variability conditional on the fixed split, with a normal-difference
  approximation. No broader data-sampling uncertainty is implied.

## Queued stages and outputs

Reuse `jobs/stage1_disjoint_c4.sh` with the 15-pair config, existing
`results/stage1/fashion_d4` root and `TASK_STUDY_SCALAR_WARD=1`:

1. `scalar-ward`, array 0–4%4: existing checkpoints only. Writes
   `scalar_ward/pair_<r>/`, including three new models and duplicate audits.
2. `summarize-control`, CPU after stage 1: joins the initial five pairs under
   `summary_control_5pairs/`, preserving the original `summary/` directory.
3. `train-all-pairs`, array 10–29%4 after stage 1: index/2 selects pair 5–14,
   even/odd indices select A/B. Exactly twenty new source models.
4. `compare-all-pairs`, array 5–14%4 after training: new baseline directories
   and nine reconstruction/control candidates per pair.
5. `summarize-expanded`, CPU after comparisons: verifies source/protocol and
   coverage, then writes `summary_15pairs/comparison.md` and JSON. Expected
   coverage is 600 result rows, including all 135 Ward/control candidates.

The old five-pair files and maps remain unchanged. Existing group-aware
matcher functions are checked against the pre-extension AST. Completion of
a job does not turn a failed automatic recovery check into a passed control;
the summaries expose those checks separately for official ZipIt and scalar
Ward. No runtime optimization or new architecture is included in this run.

Submission IDs and hashes: `results/stage1/fashion_d4/confirmation_submission.json`.
No ongoing monitoring is performed after submission.

## Accepted submissions

Frozen code commit: `cd4dd84`. All submissions were accepted:

| Stage | Job | Dependency |
|---|---|---|
| Scalar Ward on existing five pairs | 28868511 | None |
| Initial five-pair control summary | 28868514 | Scalar control succeeds |
| Twenty new source trainings | 28868517 | Scalar control succeeds |
| Ten new pair comparisons | 28868518 | Training succeeds |
| Fifteen-pair / new-ten summary | 28868520 | Comparisons succeed |

Thirteen task and thirteen orbit/control tests passed. The new scalar-control
path also passed a saved-source smoke at all three depths, including strict
reload, symmetry diagnostics and separately recorded automatic duplicate
audits. Source matching functions for the group-aware variants are unchanged.
The five old source pairs are reused; all twenty new source endpoints were
verified absent before submission. No jobs are monitored after launch.

# Matched fitted-matcher comparison

Authorized 2026-11-09. Compare the existing C4 residual CNNs on disjoint
five-class MNIST, Fashion-MNIST and CIFAR-10 tasks. Reuse all completed
source pairs: MNIST 0–4, Fashion 0–4, CIFAR 0–1, twelve pairs total.
Source seeds are `(r, 10000+r)`. Do not train more sources or mix dataset
accuracies into a pooled mean. CIFAR has two pairs, not five.

The goal remains useful performance comparable to ZipIt with equivariance
retained. This experiment separates a matcher change from reconstruction
fitting; it does not require the structured method to beat the scalar method.

## Frozen comparisons

All four evaluated methods receive the same source checkpoint pair, training
calibration images, source activations, spatial samples and target width:

| Method | Initial partition | Fitting |
|---|---|---|
| ZipIt | Pinned official greedy scalar matcher, alpha .3 / beta 1 | None; original M/U retained |
| ZipIt + reconstruction fit | Same official partition | Anchored raw-moment fit, strength 1 / relative ridge 1e-4 |
| Unconstrained Ward + reconstruction fit | Scalar Ward, unrestricted pair proposals | Identical anchored fit / Q / strength / ridge |
| Equivariant ZipIt | Ward with group-closed proposals and canonical regular output | Same fit objective and hyperparameters; legal intertwiner anchor |

Ward variants minimize the same standardized reconstruction SSE increase
per removed coordinate. The group-closed matcher must score all forced
identifications together; the scalar matcher can remove one coordinate at
a time. Both allow within-source and cross-source merging, with no alpha
reuse penalty or beta within-source budget. Neither uses the official
min-similarity update. The fitted scalar variants are unconstrained after
their own partitions; all fitted variants use the same C4-symmetrized
uncentered second moment. Fitting does not optimize labels or gradients.

Same-width merged output: 6/12/24 canonical regular fields for the structured
method, 24/48/96 scalar coordinates for all methods. The scalar models have
no guaranteed group action. Nine full-depth maps comprise three stage-tied
residual streams and six independent branch-hidden maps. Match stream maps
on stage-end BN/ReLU outputs and branch maps on second-ReLU outputs.

Evaluate one, two and six shared residual blocks. Full-depth maps/branch
maps are fitted once per pair. Two-block maps select full-depth indices
0,3,4; one-block matching changes only the stream endpoint and retains the
same first branch map. Partial models retain the original nonlinear source
suffixes; six-block models physically store one backbone and linear task
heads only. Source checkpoints and the architecture/training recipe remain
unchanged. Old result files are not overwritten.

## Normalization controls

The primary condition at each depth uses each partition's initial mean map
to initialize normalization affine coefficients, followed by the same
training-only BN reset on 4,096 images/four rotations. Fitted Ward uses its
own Ward anchor, never the official ZipIt anchor. The structured model ties
normalization over canonical regular group orbits; scalar models normalize
coordinates independently. Thus the paired Ward comparison measures the
complete symmetry-respecting construction, including necessary normalization
tying; it does not isolate the linear-map constraint from normalization.

At full depth only, report a second condition for **all four methods**:
correct block-six BN1 using the fixed source evaluation-affine transport
`T=M D U`, `t=M b`, then sequentially recalibrate only block-six BN2 and final
BN running moments. Use the same pooled FP64 evaluation-input estimator and
4,096 images/four rotations for every method. All other affine coefficients,
maps, convolutions, heads and earlier statistics are bitwise frozen relative
to that method's primary-condition checkpoint. Include the explicit affine
1x1 matrix operation in FLOPs. Neither choose a different condition per
method nor silently treat the corrected control as unmodified ZipIt.

This yields **18 rows per source pair**: two original specialists, twelve
primary merged rows (four methods × three depths), and four corrected
full-depth rows. Twelve pairs give **216 rows**, of which 192 are merged
candidates. Small GPU gates are separate execution checks, not scientific
rows, and cannot select a method or normalization condition.

## Data, correctness and reporting

Use each dataset's existing fixed development split. Calibration uses the
same deterministic balanced 4,096 training-image selection across methods
and seeds. Matching/fitting uses its first 1,024 images and shared spatial
rows (up to 512 per batch/action); all four C4 actions are included. Labels
are used to balance calibration tasks, not to fit maps. BN reset uses all
4,096 images. No random training crops/flips during calibration. Evaluate
all 5,000 validation images/four actions. Test data remains reserved.

Run existing source export, uncompressed source recovery, duplicate/oracle,
official graph transport, map/intertwiner and strict-reload gates. Add
automatic duplicate recovery audits for scalar Ward on the same activation
statistics. A failed recovery is reported as failed and stops the job; it
cannot be counted as a passed test. All structured candidates must pass
hidden equivariance and output invariance checks. Scalar errors use the
canonical action as a diagnostic, without claiming scalar equivariance.

Persist activation statistics, all initial/fitted maps, per-map reconstruction
diagnostics, duplicate audits, checkpoints, predictions and protocol/source/
implementation hashes. Verify exactly unchanged tensors outside the declared
full-depth normalization intervention. No uncompressed backbone may remain
inside a full-depth candidate.

Tables retain Model A, Model B, ZipIt, ZipIt + reconstruction fit and
Equivariant ZipIt, adding **Unconstrained Ward + reconstruction fit** before
the equivariant row. Columns remain FLOPs (G), Joint, Task A, Task B, Avg
and invariance error. Starred source zeros mean the opposite-task head is
absent. Report mean ± sample SD over each dataset's declared cohort and
per-pair results, with paired differences for:

- Equivariant Ward fit minus unconstrained Ward fit.
- Unconstrained Ward fit minus official ZipIt fit.
- Official ZipIt fit minus unfitted ZipIt.

Keep depths and normalization conditions separate. FLOPs include actual
convolutions/matmul, explicit maps and both heads; no latency claim. A
two-pair CIFAR result is exploratory; do not imply five-pair confirmation.

## Execution

Implementation stays in `experiments/mnist/residual_merging.py`, reusing
`scalar_ward`, `orbit_ward` and the common anchored reconstruction solver.
CLI commands: `matched` and `matched-summary`; the latter requires an
explicit declared `--replicates` cohort and rejects missing/duplicate pairs.
The job dispatcher is `jobs/residual_matched.sh`.

Array indices 0–4 are MNIST pairs 0–4; 5–9 Fashion pairs 0–4; 10–11 CIFAR
pairs 0–1. Three GPU gates use indices 0,5,10, with at most two A100s in
parallel. The full array waits for **all three gates** to succeed and also
uses at most two A100s. A CPU summary job waits for all twelve full jobs,
then writes one dataset summary each. Invalid dependencies cancel rather
than leave misleading runnable follow-ups. The dispatcher submits nothing
itself. All submissions and source/code hashes are recorded in a central
launch receipt. No additional source training is included.

CPU verification: **31 residual tests pass**, including the new end-to-end
matched experiment/summary and a separate check that Ward normalization
actually uses its own partition. Those two tests were rerun after the final
changes. An independent read-only audit on existing full-calibration
statistics passes **198/198 scalar-Ward duplicate-recovery fixtures** across
all ten grayscale pairs and CIFAR pair zero. CIFAR pair one has no prior
statistics; its new full job performs the same audit. Audit file:
`results/matched_residual_preflight_20261109/ward_duplicate_audit.json`.
Shell syntax and whitespace checks pass. Synthetic integration scores are
execution checks, not benchmark performance or hyperparameter selection.

Submitted 2026-11-09 after verification, tag **20261109T105349Z**, code
**d49ded2**:

| Stage | Job | Array | Dependency | Resources / wall limit |
|---|---:|---|---|---|
| GPU integration gates | 29016007 | 0,5,10%2 | None | One A100 each, 20 minutes |
| Full validation study | 29016008 | 0–11%2 | afterok:29016007 | One A100 each, 30 minutes |
| Per-dataset summaries | 29016011 | 0 | afterok:29016008 | CPU-only, 5 minutes |

Both GPU arrays cap concurrency at two; the dependency chain prevents them
from overlapping. All accepted with the scheduler's low-budget warning.
These wall limits are conservative bounds, not measured cost estimates.
Central receipt/configs/source hashes/implementation hashes/commands:
`results/matched_residual_launch_20261109T105349Z/submission.json`.
Reports will be:

- `results/matched_residual_launch_20261109T105349Z/summary/mnist/report.md`
- `results/matched_residual_launch_20261109T105349Z/summary/fashion_mnist/report.md`
- `results/matched_residual_launch_20261109T105349Z/summary/cifar10/report.md`

Per-pair outputs use each dataset's existing result root under
`matched_20261109T105349Z/seed_<r>/`; execution gates use
`check-matched_20261109T105349Z/seed_0/`. All jobs completed. No further
source training, test evaluation or follow-up beyond this fixed chain.

## Completed results

All three gates, twelve full comparisons and CPU summary job completed 0:0.
Full jobs took 3:08–3:26 each; GPU gates 2:28–2:36; summary 0:28.
All results below are development validation/four C4 actions. These are the
fixed existing cohorts: five/five/two source pairs, never a pooled dataset
average. Task-average accuracy (%), mean ± sample SD:

| Dataset | Shared blocks | ZipIt | ZipIt + fit | Unconstrained Ward + fit | Equivariant ZipIt |
|---|---:|---:|---:|---:|---:|
| MNIST | 1 | 62.44 ± 9.10 | 75.23 ± 7.05 | 74.67 ± 12.63 | 73.96 ± 8.02 |
| MNIST | 2 | 47.93 ± 7.84 | 66.62 ± 7.42 | 64.04 ± 5.38 | 66.11 ± 6.92 |
| MNIST | 6 | 30.27 ± 2.92 | 39.75 ± 4.03 | 39.04 ± 2.87 | 35.72 ± 6.37 |
| Fashion-MNIST | 1 | 52.43 ± 11.09 | 57.59 ± 18.44 | 59.84 ± 13.74 | 66.04 ± 8.46 |
| Fashion-MNIST | 2 | 47.77 ± 15.55 | 52.57 ± 16.42 | 57.09 ± 14.99 | 57.86 ± 12.38 |
| Fashion-MNIST | 6 | 27.96 ± 7.62 | 35.07 ± 11.11 | 36.47 ± 8.20 | 39.50 ± 7.84 |
| CIFAR-10 | 1 | 89.98 ± 0.08 | 91.94 ± 0.28 | 92.14 ± 0.29 | 91.59 ± 0.47 |
| CIFAR-10 | 2 | 87.67 ± 0.84 | 91.20 ± 0.32 | 90.54 ± 0.37 | 90.18 ± 0.14 |
| CIFAR-10 | 6 | 54.50 ± 5.90 | 69.15 ± 0.27 | 66.60 ± 1.83 | 50.15 ± 9.29 |

The same full-depth BN1 affine transport and downstream recalibration,
applied to all four methods, gives:

| Dataset | ZipIt | ZipIt + fit | Unconstrained Ward + fit | Equivariant ZipIt |
|---|---:|---:|---:|---:|
| MNIST | 30.35 ± 3.29 | 39.65 ± 3.93 | 39.25 ± 2.83 | 35.89 ± 6.37 |
| Fashion-MNIST | 28.11 ± 7.76 | 34.52 ± 9.81 | 36.38 ± 8.05 | 37.84 ± 6.70 |
| CIFAR-10 | 53.42 ± 6.31 | 69.13 ± 2.34 | 67.64 ± 0.42 | 55.81 ± 3.95 |

Interpretation:

- On MNIST, adding fitting to scalar controls explains much of the previous
  gain over plain ZipIt. Partial structured merging is close in mean to
  fitted official ZipIt (gaps 1.27/0.51 pp); the full structured merge is
  weaker. This is descriptive closeness, not a formal equivalence test.
- On Fashion, structured means remain higher than both fitted scalar
  controls, with substantial variability. Relative to unconstrained Ward,
  structured is higher on 4/5 pairs at one block, 4/5 at two blocks and
  3/5 at full depth. Higher mean is not uniform seed dominance.
- On CIFAR, partial structured merging is within 0.55/0.36 pp of Ward fit
  at one/two blocks and 0.35/1.02 pp of official fit. Full sharing loses
  considerably more than either fitted scalar control on both source pairs.
  The correction reduces this gap but leaves 55.81% versus 67.64/69.13%.
- BN correction is dataset-dependent: structured means change
  35.72→35.89% MNIST, 39.50→37.84% Fashion, 50.15→55.81% CIFAR. This
  does not justify a universally beneficial normalization repair, or
  selecting normalization conditions separately per method/dataset.
- Structured invariance means range from 3.48e-13 to 2.11e-12, including
  corrected rows. Scalar controls have substantial output invariance error.
  The performance comparison includes orbit-tied versus scalar BN; it does
  not isolate the effect of a linear intertwiner constraint alone.

Independent saved-artifact verification recomputes all **216 prediction
rows**, **504 fitted maps** (largest FP32 coefficient difference 1.86e-9),
**72 aggregate groups**, and **36 paired-difference groups**. All 24 source
hashes, implementation hashes, 216 runtime check booleans and 1,008 automatic
duplicate-recovery fixtures pass. Frozen maps across depths match. All 48
corrected models preserve 20,534,896 non-target tensor entries, calibration
counts and declared affine targets. No new forward evaluation, test access
or jobs during this check.

The central `report.md` contains the overview and paired differences; each
dataset's summary retains the full six-row source/merge tables with FLOPs,
joint, both task accuracies, mean and invariance for all conditions. The
central `verification.json` records audit coverage. These files are under
`results/matched_residual_launch_20261109T105349Z/`.

## Frozen-map intermediate-depth extension

Authorized 2026-11-09: add three, four and five shared blocks for every
method and all twelve source pairs from the completed matched comparison.
Use `matched-depth` and `matched-depth-summary` in the existing module,
with the existing job dispatcher stages `depth-check`, `depth` and
`depth-summary`. Reference tag is `20261109T105349Z`.

Every nine-map set is loaded verbatim from the completed full-depth
checkpoint directory. No activation matching, decoder fitting or source
training is repeated. Shared-prefix coefficients are copied exactly from
that method's cached baseline backbone. At each new boundary, retain the
two original source suffixes and decode before their first BN/ReLU. Update
BN statistics using the same 4,096 training images/four rotations; keep the
partition-mean affine coefficients. No new affine correction is applied at
the middle depths. Projection blocks are 3 and 5, and introducing them also
activates the next frozen stage stream map.

Recompute two blocks as an implementation anchor with the same cached maps
and verify full-validation predictions/accuracies reproduce the completed
comparison. The three new depths add **144 scientific candidate rows**
(12 pairs x 4 methods x 3 depths). The original 216 rows are copied unchanged
into each extended curve, yielding 360 rows across datasets; the 48 fresh
two-block anchor checks are separate controls. Preserve both original
six-block normalization conditions. Do not treat cached rows as independent
new experiments.

Check uncompressed/source-oracle recovery, source/config/calibration
identity, cached prefix coefficient equality, strict reload and structured
hidden/output symmetry at the new depths. Summaries require the same
five/five/two cohorts, all six baseline depths and the original corrected
full-depth condition, with paired differences and the full requested tables.
Test remains untouched. Three dataset gates precede the full twelve-pair
array, capped at two A100s, then CPU summaries; invalid dependencies cancel.

The independent additional capacity setting is discussed in
[the capacity proposal](https://github.com/edovergna/equivariant-model-merging/blob/3e567368ce7f4963819d73402b7c4276c94cbd4d/docs/residual-capacity-plan.md); it does not alter these
source checkpoints, frozen maps or normalization rules.

Verification before submission: all **31 residual tests pass**, including
the end-to-end original matched study → frozen depth extension → complete
six-depth summary. Tests verify all 18 cached rows unchanged, frozen maps
bitwise identical, four two-block anchor reproductions, strict reload,
regular symmetry, 42 aggregate groups and 21 paired-difference groups for
a complete single-pair fixture; incomplete original curves are rejected as
extended summaries. Shell syntax and whitespace checks pass. Synthetic
scores are execution checks only.

Submitted extension after verification, tag **20261109T114902Z**, code
**a437488**: GPU gates **29020346**, full twelve-pair array **29020347**
with `afterok:29020346`, CPU summaries **29020350** with
`afterok:29020347`. Gate indices 0,5,10%2; full 0–11%2; CPU zero.
At most two A100s concurrently, 20-minute GPU limits, 5-minute CPU limit,
invalid-dependency cancellation. All accepted with the low-budget scheduler
warning. Receipt/source/backbone/map/code hashes and commands:
`results/matched_residual_depth_launch_20261109T114902Z/submission.json`.
Per-dataset extended reports will be under that launch directory's
`summary/{mnist,fashion_mnist,cifar10}/report.md`. Depth results pending.


## Completed ordinary ResNet fitting portability pilot

All gate, two-pair comparison and summary jobs completed with exit zero.
36 condition rows; saved prediction accuracies independently reproduced.
Default raw identity-view fit, relative ridge 1e-4:

| Shared blocks | ZipIt Avg | Fitted Avg | Gain | Joint before → after |
|---|---:|---:|---:|---:|
| 3 | 95.93 ± 0.01 | 96.60 ± 0.20 | +0.67 pp | 80.66 → 81.84 |
| 6 | 95.02 ± 0.37 | 95.89 ± 0.69 | +0.87 pp | 78.12 → 80.55 |
| 9 | 92.45 ± 1.03 | 94.55 ± 0.47 | +2.10 pp | 73.76 → 79.04 |

Default gains on pairs 0/1: 0.80/0.54, 1.10/0.64 and 3.16/1.04 pp.
Held-out reconstruction improves at all 12 interfaces in both pairs. Ridge
curves are stable over 1e-6..1e-2. Results support portability to an ordinary
architecture; they do not establish novelty or an equivariance result.
All automatic initial-partition mean/copy duplicate diagnostics failed
(max logit errors about 0.22–0.43); required uncompressed/oracle recovery,
feature-site parity, official transport audit and strict reload passed.
Retain flags; do not invent a cause for the duplicate failures.
Five source pairs are trained, but merge results currently cover only 0/1.

The pinned architecture, source training, and scalar merge adapters are in
`experiments/mnist/ordinary_resnet.py`, `ordinary_training.py`, and
`ordinary_merging.py`. Configuration: `configs/cifar10/ordinary_resnet20_x4.json`.
The `jobs/ordinary_resnet_{check,train,merge,summary}.sh` launchers and
`scripts/summarize_ordinary_merges.py` reproduce this control. Artifacts:
`results/ordinary_resnet_launch_20261111T082842Z/merge_summary/`.
All scores are development-validation results; the test set remains reserved.

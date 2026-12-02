# Canonical regular D4 residual confirmation — 2026-11-19

Authorized: validate and launch the final construction on a noncommutative group.
This extends the current canonical regular/full-fit residual construction, rather
than treating the earlier mixed-representation D4 CNN study as equivalent evidence.

## Frozen design

- CIFAR-10; same disjoint five-class tasks, fixed train/validation split and 200-epoch
  SGD source recipe as the C4 ×4 study. No test data is evaluated.
- Five independent pairs, task A seeds 0–4 and task B seeds 10000–10004. All ten
  D4 sources are newly trained; there is no checkpoint reuse between pairs.
- Six preactivation residual blocks, including four identity and two projection
  shortcuts. D4 fields 12/24/48 give scalar widths 96/192/384, matching C4 ×4.
  Native learned parameter counts are not matched across groups and must be reported.
- Full-backbone sharing, half the concatenated source scalar width, separate
  transported task heads. No task-specific nonlinear suffix or runtime decoder.
- Five methods on identical saved source moments: original scalar ZipIt, ZipIt
  plus fitting, unconstrained scalar Ward plus fitting, canonical regular D4 Ward
  with equal means, and canonical regular D4 Ward plus fitting.
- Same training-only calibration images (1,024), BN reset images (4,096),
  alpha=.3, beta=1, relative ridge=1e-4 and fit strength=1 as the C4 study.
  Matching moments, recalibration and validation cover all eight D4 actions.
- BN affine initialization uses each method's unfitted partition. Fitting uses
  no labels or gradient optimization. Class labels only balance calibration selection.
- Baseline normalization is the primary and only normalization condition here;
  the exploratory C4 downstream-normalization intervention is not added.
- Report task A/B, task mean and joint validation accuracy, numerical symmetry,
  native/expanded/merged resource counts, and paired fitting/control differences.
  Means and sample SDs describe initialization variability on one fixed split.
  There is no performance-dependent early stopping or hyperparameter selection.

## Required gates and sequencing

1. Regression tests include native ESCNN versus finite-group action ordering,
   all 64 D4 products, noncommutativity, source forward/backward/reload, canonical
   map/fitting audits, and rejection of a rotation-only map that fails reflection.
2. A small actual five-method pipeline runs on synthetic images. All structured
   merged models are checked at 50 hidden sites under all eight group elements.
3. The full-width source passes native equivariance, shortcut, gradient and reload
   checks. One epoch per task estimates training time; a 1.5× margin must fit the
   six-hour per-source allocation.
4. Train the first source pair. Run the real full-width merge gate on reduced
   calibration/validation counts; its scores are execution diagnostics only.
5. After that gate, train the remaining eight sources. Evaluate all five full
   comparison pairs using frozen settings. A dependent summary verifies source
   hashes, cohort coverage and every saved prediction row before aggregating.

Exact export, uncompressed recovery, oracle duplicate transport, checkpoint
reload, intertwiners, group law, regular block structure and structured hidden/output
symmetry are strict gates. Greedy automatic duplicate recovery is recorded as a
separate diagnostic; failure does not silently change or disqualify a matcher.
Structured limits match the existing residual study: hidden relative RMS 2e-5,
head intertwiner max error 2e-5, output invariance MSE 1e-8.

## Reproducibility

Configuration: `configs/cifar10/stage3_residual_d4_matched.json`.
Runner: `experiments/planar/d4_residual.py`; launcher: `jobs/d4_residual.sh`.
Each launch has an isolated `code/` snapshot, frozen config and implementation
hashes, source and merge artifacts, gate receipts, and Slurm dependency IDs in
`jobs.json`. Shared data and the pinned clean ZipIt dependency are linked into
that snapshot. Subsequent working-tree edits cannot change queued job code.

This is validation evidence for the finite noncommutative D4 case. It is not
an experiment on arbitrary continuous rotations or molecular architectures.

## Submitted launch

Artifacts: `results/d4_residual_launch_20261119T173824Z`. All six scheduler stages were accepted.

| Stage | Slurm job |
|---|---|
| gate | 29480059 |
| pilot | 29480060 |
| merge-gate | 29480061 |
| sources | 29480062 |
| merge | 29480063 |
| summary | 29480064 |

At submission the GPU gate was pending for priority; all subsequent stages were
pending on success dependencies. Training/merge arrays run at most two tasks at once.
Prelaunch checks covered 38 residual/D4 regression cases: 37 passed initially;
a missing-group compatibility error was fixed, and the affected case plus both
D4 cases passed on rerun. GPU and real-source gates remain scheduled checks,
not completed evidence. No D4 performance results are claimed yet.


## Completed and independently checked — 2026-11-20

All six scheduler stages completed successfully: source gate, ten source trainings,
real-source merge gate, five full comparisons and summary. No jobs remain active.
An independent check recomputed all 25 saved prediction rows (5,000 validation
images × 8 actions), including task/joint accuracy and output invariance, verified
10 unique source hashes, and reproduced all aggregate means and sample SDs exactly.
Receipt: `results/d4_residual_launch_20261119T173824Z/summary/verification_20261120.json`.

Validation only; five independent source pairs, fixed CIFAR-10 split; mean ± sample SD.

| Method | Task mean (%) | Joint (%) |
|---|---:|---:|
| official_scalar | 74.97 ± 4.01 | 53.60 ± 4.13 |
| scalar_fit_full | 85.55 ± 2.03 | 65.42 ± 3.22 |
| ward_fit_full | 84.63 ± 2.33 | 64.09 ± 2.75 |
| regular_equal | 68.96 ± 2.02 | 47.06 ± 1.56 |
| regular_full | 80.40 ± 4.02 | 58.97 ± 5.39 |

Fitted equivariant minus unfitted joint gain is +11.912 pp (sample SD 3.907),
positive in all five pairs. Against original scalar ZipIt, fitted equivariant
joint gain is +5.3725 pp (4/5 wins); task-mean gain is +5.427 pp (5/5 wins).
Against fitted scalar ZipIt, the equivariant method loses 6.4515 pp joint and
5.149 pp task mean, with both deficits present in every pair. It also trails
fitted scalar Ward in every pair (mean joint deficit 5.1185 pp).
Unfitted equivariant merging trails original scalar ZipIt on both aggregate metrics.

Fitted equivariant maximum hidden relative RMS is 1.2833e-6 across 50 sites and
all eight actions; maximum output invariance MSE is 7.610e-13. All strict map,
transport, source/export, uncompressed/oracle recovery and reload gates passed.
The official scalar initial-partition duplicate diagnostic fails one of 18
fixtures in pair 0, inherited by its fitted variant; this is retained explicitly
and was not a strict gate. Other recorded matcher duplicate diagnostics pass.

Interpretation: the final canonical regular/full-fit construction extends
successfully to noncommutative D4, including full residual transport; fitting
consistently improves its accuracy here. This does not establish accuracy parity
with fitted unconstrained controls. The larger gap relative to C4 is a finding,
not evidence by itself of its cause. Native sources have 695,201 parameters each;
matching C4 scalar widths does not match native parameter counts.
All results remain validation-only on one fixed split.


## Parameter-matched rerun submitted — 2026-11-20

User authorized matching C4 ×4 parameters as closely as possible and rerunning.
Native architecture audit selected D4 fields **17/34/68**, scalar channels
**136/272/544**, and **1,394,226** trainable parameters per source, compared
with C4 ×4 **1,390,397**: +3,829 (+0.275389%). This is the closest integer
base-field width preserving stage ratios 1:2:4. Neighboring D4 counts:
16/32/64 = 1,235,157; 18/36/72 = 1,562,927.

Only the architecture fields change from the completed D4 configuration.
Same CIFAR-10 split, five seed pairs, six blocks, 200 epochs, five methods,
50% concatenated-width compression, fitting and normalization settings.
Ten new specialists are trained. Code is copied byte-for-byte from the successful
prior snapshot; parameter and native source gates run again at the new width.
This matches parameters, not channels or FLOPs. Test data remains reserved.

Launch: `results/d4_parammatch_launch_20261120T090307Z`.
Configuration: `configs/cifar10/stage3_residual_d4_parammatch.json`.
Architecture audit and frozen protocol are in the launch directory.

| Stage | Job |
|---|---|
| gate | 29507633 |
| pilot | 29507634 |
| merge-gate | 29507635 |
| sources | 29507636 |
| merge | 29507637 |
| summary | 29507638 |

All stages accepted; subsequent stages wait on successful gates. No new accuracy
results are available at submission. At most two array tasks run concurrently.
Merge allocations increased to 12 hours to allow wider map matching/audits;
source allocations remain six hours with a required 1.5× timing margin.


## Parameter-matched rerun completed — 2026-11-21

All jobs 29507633–29507638 and their array tasks completed successfully.
No jobs remain active. Ten independently trained sources, five full-backbone
comparisons and the summary are complete. An independent check reproduced all
25 saved prediction rows, output invariance metrics and aggregate means/sample
SDs exactly. Ten source hashes were verified, with no previous checkpoints reused.
Only architecture.fields differs from the prior D4 config; calibration IDs match.
Receipt: `results/d4_parammatch_launch_20261120T090307Z/summary/verification_20261121.json`.

Validation only; five independent source pairs, fixed CIFAR-10 split; mean ± sample SD.

| Method | Task mean (%) | Joint (%) |
|---|---:|---:|
| official_scalar | 81.35 ± 3.25 | 60.29 ± 3.92 |
| scalar_fit_full | 88.81 ± 1.54 | 70.44 ± 2.60 |
| ward_fit_full | 88.52 ± 1.74 | 69.89 ± 2.83 |
| regular_equal | 73.83 ± 4.92 | 51.38 ± 4.67 |
| regular_full | 85.36 ± 2.02 | 64.98 ± 3.15 |

At approximately matched C4 ×4 native parameters (D4 1,394,226 versus C4
1,390,397), fitted equivariant D4 joint accuracy rises from 58.968% to 64.984%
(+6.016 pp), improving in all five seed pairs. Unmerged joint accuracy rises only
from 81.480% to 82.056% (+0.576 pp), so source-relative merging loss falls
from 22.512 to 17.072 pp. This supports a beneficial capacity effect in this
setting; it does not establish a universal group-size scaling law.

Fitting improves equivariant joint accuracy by 13.604 pp, positive in all pairs.
Fitted equivariant beats original scalar ZipIt in every pair (+4.693 pp joint),
but trails fitted scalar ZipIt in every pair (-5.4595 pp joint; -3.4475 pp task mean)
and fitted scalar Ward (-4.904 pp joint). The gap to fitted scalar ZipIt narrows
from 6.4515 to 5.4595 pp joint relative to the narrower D4 study; it remains material.
Matching native parameter counts therefore does not close the within-D4 gap.

Fitted equivariant maximum hidden relative RMS is 1.333e-6 and output invariance
MSE is 6.022e-13. All strict numerical/transport/reload gates passed. The original
scalar partition duplicate diagnostic fails one fixture each in pairs 0, 2 and 3,
inherited by its fitted variant; Ward and regular diagnostics pass. These remain
reported diagnostics rather than hidden exclusions.

Expanded inference cost: unmerged pair 10.9233 GFLOPs; merged model 5.63295 GFLOPs.
The previous narrower D4 merged model used 2.81134 GFLOPs. Parameter matching
is not compute matching. All reported scores remain validation-only on the fixed
CIFAR-10 split and all eight D4 actions; no test data was evaluated.

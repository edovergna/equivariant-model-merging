# Frozen fitted-map transfer — 2026-11-05

The user authorized the first two transfer steps: existing C4 MNIST/Fashion
checkpoints, followed by the separately trained spherical CNN. No source
training or residual CNN is included. The target remains useful accuracy
comparable to ZipIt with the appropriate equivariance preserved.

## Completed transfer findings — 2026-11-05

All three transfer settings are complete, including Fashion pair 1 (28918919)
and its summary (28918922). The compatibility and representation-rounding
retries are preserved below. No jobs remain queued or running for this study.

Task-aware validation means after the common BN reset:

| Setting | Shared stages | Equal means | Half fit | Full fit |
|---|---:|---:|---:|---:|
| C4 MNIST, five pairs | 2 | 83.79 +/- 4.90% | 91.18 +/- 3.79% | 92.09 +/- 3.14% |
| C4 Fashion-MNIST, five pairs | 2 | 69.15 +/- 6.00% | 80.74 +/- 2.57% | 82.88 +/- 0.75% |
| D4 Fashion-MNIST, fifteen pairs (prior reference) | 2 | 72.70 +/- 7.01% | 80.97 +/- 3.72% | 83.59 +/- 3.02% |
| Spherical S2CNN, two pairs | 1 | 97.68 +/- 0.11% | 97.10 +/- 1.13% | 96.69 +/- 1.19% |
| Spherical S2CNN, two pairs | 2 | 94.46 +/- 1.32% | 95.40 +/- 0.31% | 93.81 +/- 1.59% |

On C4 MNIST, full fit improves all five seed pairs and both individual tasks
on every pair: +8.30 pp over equal means, paired 95% CI [5.83, 10.77].
Half fit also improves all five pairs, +7.39 [5.45, 9.33]. Original scalar
ZipIt gives 84.80 +/- 3.26%; the unmerged reset-BN source pair gives
97.88 +/- 0.18%. Full-fit A/B accuracies are 95.99/88.18%, joint 77.06%,
versus equal means 91.75/75.82%, joint 65.74%. Full-fit invariance MSE is
below 1.08e-12; hidden equivariance relative RMS is below 3.64e-7 across all
fifteen fitted/control models. All twenty-five comparison prediction rows
and aggregate moments were independently verified; the five reproduced
equal-average task means match their saved controls exactly.

On C4 Fashion-MNIST, full fit improves all five pairs and both tasks on every
pair: +13.73 pp [6.43, 21.02] over equal means. Half fit also improves each
task on every pair, +11.59 pp [5.05, 18.13] task mean. Full-fit A/B accuracy
is 78.00/87.75%, joint 60.88%, versus equal means 63.49/74.81%, joint 47.27%.
Original scalar ZipIt gives 64.92 +/- 8.70% task mean, joint 44.05%; unmerged
sources give 93.76 +/- 0.28%, joint 75.44%. Full-fit invariance MSE is at most
1.69e-12; hidden relative RMS across all fifteen fitted/control models is at
most 4.72e-7. All twenty-five comparison prediction rows and their aggregates
are independently verified, and equal-average controls reproduce exactly.
Parameter counts match within each source pair; no timing was rerun.

Across the three planar benchmarks, the frozen full-fit rule improves every
seed-pair case, and each individual task, while preserving equivariance.
This is evidence across two datasets and two groups in the same small-CNN
family; it does not establish performance on residual or attention models.
The D4 reference's original scalar ZipIt mean is 72.53%; full fit is 83.59%.

The spherical fit does not show the large gain found in the planar runs.
At depth two, half-fit task-mean deltas are -0.21 pp (cross23) and +2.10 pp
(cross32), whereas full fit gives -0.46 and -0.83 pp. At depth one, full fit
also lowers both pairs. The two-stage half-fit mean gain is therefore +0.95 pp
but is not consistent across these two pairs. Useful accuracy remains close
to the frozen whole-field baseline. Unmerged task mean is 99.44%; two-stage
joint accuracy is 82.75% equal means, 83.71% half fit, 81.27% full fit.
These results are limited to whole-field channel mixing and these shallow
interfaces; they do not test arbitrary SO(3) orientation-space compression.

All spherical native transport/reload controls pass; maximum tested general
spectral SO(3) field-map commutator is 3.58e-7. Independently verified all
thirty-six before/after prediction rows (eighteen models, two states) on
5,000 validation examples with both stored views. This field-map check is
distinct from whole-network continuous-rotation discretization/aliasing.

Verification receipts are `fitted_maps/summary/verification.json` under both
C4 result roots and `summary/verification.json` under the spherical transfer
root. Full per-task/joint tables and all candidates are retained. No model
was retrained and no test-set evaluation was performed.

## Planar C4 transfer

Reuse the five independent pairs for each dataset, the exact saved mixed-Ward
partitions and natural-source training moments, and two shared convolutions.
Compare reproduced equal averaging, half fit and full fit. Relative ridge
remains 1e-4; strengths remain .5 and 1. Output actions, widths, source/task
heads, BN affine initialization and the 4,096-image reset policy are fixed.
Original scalar ZipIt and unmerged source scores appear in each final table.
The scalar-Ward control is included only if it already exists; none is
invented for the older C4 runs.

The original MNIST run has an older directory layout and pair 1 includes
projection-only diagnostics. Input resolution handles those paths explicitly;
the reproduced-control check selects actual shared-prefix rows. Source
checkpoints and all earlier results remain unchanged.

Outputs: `results/stage1/{disjoint_c4,fashion_c4}/fitted_maps/` with per-pair
maps, predictions, strict-reload checks and protocols. Each dataset's summary
is `fitted_maps/summary/report.md`. One gate pair precedes the other four,
with a CPU summary after successful completion.

## Spherical architecture transfer

Reuse the four S2CNN separate-task specialists and the two existing cross-task
pairs: digits0_4 seed 2 + digits5_9 seed 3 (`cross23`), and the reverse seeds
(`cross32`). These pairs use disjoint checkpoints, but two pairs support only
an exploratory architecture-transfer result.

Freeze the beta=1 whole-field matches from
`results/spherical_mnist/merging/task_sweeps/job_28651430/`. The source hashes,
1,024 training calibration image IDs, all BN-reset IDs and validation IDs
must reproduce the old protocol. Existing pinned-matcher conformance and
duplicate-recovery controls are reused only after those identities pass.

Fit coefficients between complete SO(3) fields, shared over every orientation:

    y_k(h) = sum_s M[k,s] x_s(h),
    reconstructed_x_s(h) = sum_k U[s,k] y_k(h).

The matrices act on channels, while rotations act on the separate group
coordinate h, so these maps commute with every SO(3) action. No orientation
coordinates are removed, aligned by interpolation or treated as a finite
permutation group. This preserves the existing group-grid/bandwidth and
native spherical kernel families. It is a narrower map family than the
general finite-group kernels used for D4, but extends equal field averaging.

The same `common.reconstruction.fit_decoder` implements the anchored residual
regression for both planar and spherical runs. It uses raw post-activation
second moments, relative ridge 1e-4 and the same two strengths. For spherical
whole-field mixing every channel matrix is admissible, so no group averaging
of the channel moment is required. Haar-weighted observations retain the
upstream spherical sampling convention.

Per seed pair, evaluate two shared convolutional stages as the primary depth,
plus one shared stage as a diagnostic. At each depth compare the frozen
official whole-field coefficients (including their epsilon), exact equal
means, half fit and full fit. Add the unmerged pair once: nine models per
pair, eighteen total. This spherical baseline is the pinned official matcher
on complete fields, not unconstrained scalar matching over orientation bins.

The first two convolution stages have no BatchNorm; retained suffix BN affine
parameters stay at their source values. As in the existing spherical study,
reset BN using the entire 55,000-image training union, with identical fixed
Haar rotations/order per model. Report both original-stat and reset-stat
scores. There is no gradient training, fitted output-head calibration, held-out
test evaluation, or validation-based choice of strengths.

Dense field transport is applied to native S2/SO3 kernel channel axes with the
existing scaling-aware adapter. The prefix executes once; source tails and
heads remain separate. The spherical adapter retains explicit field decoding
at the partial boundary, unlike the planar adapter's absorbed boundary U.
Report parameter and state-byte counts separately. No runtime gain is assumed.

Controls cover general spectral SO(3) commutation for M and U, compact native
execution versus literal source operations, fixed output widths and strict
bundle reload. Numerical rotation/truncation and nonlinear aliasing errors
belong to the native spherical model; planar 1e-12 invariance tolerances do
not transfer. Paired-view consistency is reported without calling it an exact
SO(3) equivariance certificate.

A GPU field-map check gates the two cross-task jobs. A CPU report follows
both. Output root:
`results/spherical_mnist/merging/fitted_fields/transfer_20261105/`.
Per-pair `summary.json`, `predictions.npz`, `maps.json`, training moments,
indices and checkpoints are preserved; final report is `summary/report.md`.

## Preflight and submission record

The original and shared fit implementations produce identical coefficients on
the same platform for the previous sixty D4 fits. Comparisons to saved jobs
also allow floating-point platform/thread variation. Forty C4 fits are checked
on saved training moments without inspecting new validation predictions.
Calibration receipt and submission metadata:
`results/stage1/fitted_transfer_20261105/`.

The spherical CPU controls and a full tiny task-fit/report integration fixture
pass, including real native kernels, BN reset and bundle reload. Metrics/data
lookup are stubbed in the integration fixture, so its scores are not results.
No idle job monitoring is performed after submission.

Preflight completed: 19 orbit/map tests, 13 task tests and 2 spherical tests
passed. All forty C4 maps fit successfully. On the same platform the shared
helper reproduces the original implementation exactly on all sixty D4 maps;
maximum difference from the saved GPU-job decoder files is 7.92e-15.
Spherical CPU map commutators are at most 3.58e-7. These are mathematical and
execution checks, not new validation-performance results.

## Accepted submissions

Frozen code: `888e07b`. All submissions were accepted:

| Setting | Gate | Pair comparisons | CPU summary |
|---|---|---|---|
| C4 MNIST, five pairs | 28917661 | 28917662 | 28917663 |
| C4 Fashion-MNIST, five pairs | 28917665 | 28917667 | 28917668 |
| Spherical S2CNN, two cross-task pairs | 28917669 | 28917670 | 28917671 |

GPU phases are ordered MNIST -> Fashion -> spherical, with success dependencies
and at most four GPUs concurrently. Each planar gate executes pair zero before
its remaining four pairs. The spherical gate checks native GPU field transport
before its two pair jobs. CPU summaries depend on the corresponding pair array.
The scheduler warned that allocation budget is low; accepted jobs may be
cancelled if budget is insufficient when they start. No monitoring is performed.

## Compatibility retry

The original C4 MNIST gate 28917661 failed before saving any result rows:
its saved control records use zero-based `nodes` rather than `prefix_depth`.
Every downstream job was cancelled by the original cross-setting success
dependencies. This is an artifact-reader error, not a failed merge or failed
equivariance test; there are no fitted transfer accuracy results from that run.

The reader now selects one actual shared control using either schema, validates
the selection before map fitting/evaluation, and rejects ambiguous or missing
controls. The complete diagnostic regression exercises legacy records; all
twenty orbit/map tests pass. All 25 saved C4/D4 controls and both spherical
baseline tables were also checked directly. Numerical maps and fit settings
are unchanged. Failed artifacts and the original receipt are preserved.

The retry retains sequential GPU phases and the four-GPU cap, but uses
after-completion dependencies between datasets/architectures. Within each
setting, fitting remains gated on its own checks and summaries require all
pairs to succeed. Thus a failed setting no longer cancels unrelated settings.

Retry accepted from `5399932`:

| Setting | Gate | Pair comparisons | CPU summary |
|---|---|---|---|
| C4 MNIST | 28917836 | 28917837 | 28917838 |
| C4 Fashion-MNIST | 28917839 | 28917840 | 28917841 |
| Spherical S2CNN | 28917842 | 28917843 | 28917844 |

Original receipt: `submission_28917661_failed.json`; retry: `submission.json`
under `results/stage1/fitted_transfer_20261105/`. Failed partial outputs:
`results/stage1/disjoint_c4/fitted_maps/failed_gate_28917661_pair_0/`.
The scheduler accepted every retry with the same low-allocation warning.

## One-pair numerical retry

The corrected MNIST gate and pairs 2–4 completed. Pair 1 stopped before saving
result rows: computing its induced action in float32 for a seven-member cluster
gave a diagonal value 1.000000119, which the dense permutation check correctly
rejected against a 1e-12 tolerance. Induced actions are now validated in float64
and stored as their exact 0/1 permutations. The strict checker remains unchanged;
fitted M/U coefficients and forward-model parameters are unaffected. A regression
covers seven-member clusters for both C4 and D4.

Only MNIST pair 1 and its cancelled summary need retrying. The four completed
MNIST comparisons are preserved. Fashion was already released by the completion
dependency; spherical remains queued after Fashion. No other comparison is
restarted or cancelled for this fix.

Accepted from `49d0aeb`: pair-one retry **28918032**, after completion of
Fashion's existing pair array to preserve the GPU cap; MNIST summary
**28918033**, after that retry succeeds. All 21 orbit/map tests pass.
Receipt: `results/stage1/fitted_transfer_20261105/mnist_pair1_retry.json`.

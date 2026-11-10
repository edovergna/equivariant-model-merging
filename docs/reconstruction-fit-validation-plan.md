# Validating ZipIt with anchored reconstruction fitting

Status: existing-source stages explicitly authorized 2026-11-10. Implement
and submit the ablations without training new specialists; ordinary ResNet
training is deferred until after migration. Existing checkpoints,
scientific artifacts and fitting defaults remain unchanged.

Implementation: `experiments/mnist/fit_ablation.py`, using the existing
solver and residual adapters. Dispatcher: `jobs/reconstruction_fit.sh`.
Frozen 19-pair manifest:
`results/reconstruction_fit_launch_20261110T114431Z/study.json`.
Each pair produces 33 grid rows, or 39 for CIFAR ×2 identity diagnostics;
total 657 rows plus separate source/Ward/equivariant references.
GPU checks reproduce cached default predictions with the full historical
BN calibration pool, even though their other condition checks use smaller
evaluation/BN sets. The full runs repeat those reproduction gates. Four
new tests cover disjoint image roles, raw/sym solver behavior, direct SSE
and actual model/BN/reload/default-prediction execution; the existing
fitting objective test also passes.
Submitted GPU checks **29063888** (indices 0/12/17), full pair array
**29063889** (0–18%2), CPU summary **29063890**, invalid dependencies cancel.
Eight focused tests now also exercise the complete 657-row aggregation and
migration round trip. The real MNIST CPU gate passes all 33 grid rows and
cached default predictions at 2/4/6 blocks. Its check-only scores are not
full benchmark results. A reporting-only update adds ridge/reconstruction
and reconstruction/accuracy plots without changing fits or transport;
the launch receipt preserves both code versions.

The questions are whether fitting generalizes beyond its calibration
examples, depends strongly on regularization, needs symmetry-specific
statistics, and improves merging in an ordinary architecture. Keep the
equivariant-merging result separate from any claim that scalar fitting is
a new general-purpose contribution.

## Fixed construction and claims

For concatenated source activations x in R^n and target width k, freeze the
official ZipIt partition and its copying matrix U0 (n by k). Define
M0 = (U0^T U0)^(-1) U0^T (k by n), so M0 U0 = I. Fit the same existing
anchored residual regression, set U = U0 + Delta, and M = U^dagger.
Strength is one throughout. Relative ridge a sets
lambda = max(a trace(M0 Q M0^T)/k, 1e-12).
The original unfitted network retains the official matcher's returned M,
including its normalization epsilon. Regression uses exact cluster means
as above, matching the current implementation; record their tiny numerical
difference rather than silently replacing the official control.

All settings use the same source models, partitions, fit image IDs,
activation sites/spatial samples, target width, transport and BN policy.
Vary only the declared ridge or moment construction. No matching rerun,
task-label regression, head fitting or fine-tuning. The fitted M may be
dense and signed; the partition is its anchor, not its final sparsity.

Raw Q means the uncentered second moment E[xx^T], not a centered covariance
or Pearson matrix. Symmetrized Q averages rho(g) Q rho(g)^T over the known
source C4 channel action. This is averaging feature-coordinate actions;
it is distinct from applying rotations to calibration images, although
they can become equivalent under exact source equivariance and complete
spatial observation. The current four-action, spatially sampled statistics
may already be close to symmetric. Measure that rather than assume it.

The local reconstruction statement concerns the calibration moment and
the chosen linear subspace. It does not guarantee held-out reconstruction
or whole-network prediction accuracy. Verify the inequalities numerically
with documented FP64/FP32 tolerances; do not promote a held-out diagnostic
to a theoretical guarantee.

## Cohorts and frozen data roles

Use completed ordinary-head C4 residual sources:

| Dataset/width | Pair IDs | Purpose |
|---|---|---|
| MNIST | 0–4 | Existing five-pair replication |
| Fashion-MNIST | 0–4 | Independent dataset and larger seed variability |
| CIFAR-10 ×2 | 0–4 | Primary capacity where partial means are close |
| CIFAR-10 ×1 | 0, 1 | Capacity-stressed case |
| CIFAR-10 ×4 | 0, 1 | High-capacity/full-merging case |

Nineteen existing source pairs; no CLIP cohort. Reuse the completed
matched-depth and width-study manifests and their source hashes. Preserve
the separate original ×2 and extra ×2 source roots/configs. Report each
dataset/width separately, and use CIFAR pair IDs 0/1 for width comparisons.

For each dataset, preserve the historical 4,096-image training calibration
pool and its order. The first 1,024 images define the matching/fitting set
F; the original 4,096 define the BN recalibration pool B. F is a subset of
B, as in the existing protocol. Draw a new, class-balanced 1,024-image
diagnostic set H from the source-training partition excluding ALL of B,
using a frozen deterministic seed (20261110) and saved dataset indices.
Allocate 512 images per task, with within-task class quotas differing by
at most one image.
Use the same IDs across widths and pairs within a dataset. Confirm actual
statistics/image order against saved protocols before reusing artifacts.

H is unused by matching, fitting and BN recalibration. It was available to
source training: this is a holdout from the merging procedure, not unseen
source-training data. Keep all transformed views/spatial observations of
one image in the same set. No fit/reconstruction/BN set may contain
development-validation or test IDs. H is diagnostic only, not used to
select ridge, moment type, source checkpoints or reported winners.

Development-validation retains the existing task/joint evaluation and
source-checkpoint selection role. It has already informed research and is
not an independent confirmation set. The test set remains reserved until
the complete protocol is frozen and separately authorized for evaluation.

## Experiment 1: held-out reconstruction and solver stability

Reuse the frozen nine full-depth official partitions per pair: three
stage-tied streams and six branch-hidden maps. Reuse saved fitting sums,
products and observation counts; collect H statistics at the identical
source activation sites, with the same observation budget and four input
rotations. Do not collect statistics from an already merged network when
the objective is reconstruction of source activations.

Evaluate the existing default fit, a = 1e-4 and symmetrized Q, against
unfitted mean/copy maps, on F and H separately. Primary reconstruction
metric is normalized raw-activation SSE:

`E[||x - U M x||^2] / E[||x||^2]`.

Also record reconstruction using the original encoder (`U M0`), per-task
SSE/energy, input/output shapes, coefficient norms, condition number of U,
M0 U - I, M U - I and (for structured reference maps) intertwiner error.
Report raw and symmetrized evaluation moments explicitly. Primary H error
uses its raw moment, even when fitting used a symmetrized moment. Weight
aggregate errors by their actual energy/count; do not silently average
ratios across tasks or interfaces. Keep every interface result visible.

Question: does lower fitting error survive on different images, and are
large corrections/ill-conditioning associated with failure? Do not assume
that reconstruction and classification rankings coincide.

## Experiment 2: ridge by moment construction

Run a paired 5 by 2 grid on those exact same partitions/statistics:

| Factor | Values |
|---|---|
| Relative ridge a | 1e-6, 1e-5, **1e-4**, 1e-3, 1e-2 |
| Fitting moment | Raw Q; C4-symmetrized Q |
| Correction strength | Fixed at one |

Ten fitted conditions plus the original unfitted ZipIt control. Compute
all fits and F/H diagnostics first; fitting uses the shared CPU solver and
requires no new matching. Retain the current 1e-4/symmetrized default as
the named reference. Report the entire grid without per-pair, per-layer
or per-dataset winner selection. Record relative and absolute ridge and
how often the numerical floor is active.

Before attributing a benefit to symmetrization, report
`||Qsym - Qraw||_F / ||Qraw||_F`. A negligible difference under the existing
four-action protocol is a meaningful outcome, not a failed experiment.
Symmetry-constrained fitting is not a raw/symmetrized factor here: a raw
unconstrained regression can violate its intertwiner requirement. The
equivariant method remains a fixed existing reference, while this grid
tests the scalar fit. For a legal equivariant residual map, averaging Q
can express the same raw reconstruction objective restricted to legal
maps; it is not an arbitrary statistical requirement on all scalar fits.

Propagate each scalar fit into actual networks at **2, 4 and 6 shared
blocks**, using one full-depth map set across those depths. These boundaries
cover shallow, intermediate and full sharing without introducing the
first-block special stream fit. Keep original partition-derived BN affine
parameters and the same training-only moment reset for every condition.
Do not combine the separate full-depth affine-transport intervention with
the grid. The existing corrected results remain a secondary prior study.

This defines 19 pairs x 3 depths x 11 methods/settings = 627 merged
candidate rows, plus source/reference rows. The 57 unfitted and 57 current
default rows can be reused if statistics/config/source/transport hashes
match; new protocol metadata may differ, while inherited method settings
must match. The other 513 are new evaluations. Numerical solver changes or a
new BN stream require an explicit reproduction gate before cached reuse.

Report paired task-average changes versus unfitted ZipIt and versus the
fixed default; joint accuracy, both task accuracies, invariance, FLOPs and
runtime remain in the usual tables. Show individual pairs and mean/sample
SD within each dataset/width. Plot accuracy and F/H reconstruction against
log ridge; plot H reconstruction change against accuracy change with
dataset/width/interface/depth identifiers. Such correlations are descriptive
and do not establish a mechanism by themselves.

### Targeted moment diagnostic

At fixed ridge 1e-4, CIFAR-10 ×2, all five pairs, recompute FITTING moments
using identity-only input images and compare raw versus symmetrized Q.
Keep the official partitions selected from the original four-action
matching data unchanged. Keep BN/evaluation identical to Experiment 2.
Evaluate H under both identity-only and four-action observation protocols.
This separates coordinate symmetrization from the near-symmetry induced
by the current four-action calibration; it is a labeled secondary check.
Two conditions x five pairs x three depths = 30 additional network rows.

## Experiment 3: ordinary ResNet portability

Use the pinned official ZipIt **ResNet-20 x4**, ordinary channels
64/128/256, three postactivation residual blocks per stage, native
32x32 inputs, and two separate five-class CE readouts. Source:
`.deps/ZipIt/models/resnets.py`, revision
`1b6ca40ba7fa6203b3bb5511d404f756d3274372`. The local loader already
exposes the author's ResNet graph and recursive transport handlers; that
audit is not yet a trained-source fitting experiment.

Train five independent disjoint-task pairs on CIFAR-10 A labels 0–4 and
B labels 5–9, seeds (r, 10000+r), r = 0..4: ten new specialists. Pair 0/1
can be an engineering pilot, followed by predeclared pairs 2–4 after
correctness/resource gates, not conditional on favorable accuracy.
Reuse the validated 45k/5k split, 200-epoch SGD recipe and minimum
own-task development-validation CE checkpoint rule. Use ordinary CIFAR
random crop/flip training with native 32x32 preprocessing; no circular
mask, interpolation to 33, C4 rotation augmentation, group pooling or
CLIP targets. Freeze the complete normalization/augmentation recipe in
the launch config before any training. This uses the official architecture
with our declared CE/source-training setup, not an exact reproduction of
the paper's main CLIP-head experiment.

Fit from ordinary identity-view raw second moments. There is no assigned
internal geometric action and no C4 coordinate symmetrization. Preserve
the author's residual graph constraints, matching sites, alpha=.3,
beta=1 and half-concatenated target width. No arbitrary reshape into groups
of four. Make source predictions, uncompressed recovery, identity/oracle
recovery, unfitted parameter transport and official graph-parity checks
mandatory before evaluating independent-model merges. Report automatic
greedy duplicate diagnostics separately, preserving any failures.

Compare unfitted ZipIt with all five ridge values of fitted ZipIt at
**3, 6 and 9 shared blocks** (stage boundaries). This is 5 pairs x 3 depths
x 6 conditions = 90 candidate rows. Full sharing must physically retain
one backbone with the original task readouts. Partial suffixes must decode
before their affected operations. Apply the same BN procedure to both
methods; verify how it operates at the postactivation graph, rather than
reusing the six-block preactivation adapter unmodified.

Use F/B/H roles as above, saving ordinary-view moments and reconstruction
on F/H. Primary classification evaluation uses identity-view CIFAR images,
as in ordinary image classification. Report the usual joint/task scores
and FLOPs; separately measure C4 probability-invariance error on rotated
images as a diagnostic, without requiring invariance or averaging rotated
accuracies into the primary identity score. Never directly pool these
accuracies with the C4 architecture's four-action scores.

This establishes whether the fitting construction transfers to an
ordinary architecture. Attribution against RegMean and related regression
methods still requires a separate methodological/related-work comparison;
success here alone does not establish novelty.

## Execution order, cost gates and outputs

1. Freeze source/statistics hashes, calibration identities, sampling seeds
   and the condition grid. Implement explicit moment selection with the
   historical behavior as default; reproduce cached default maps and
   predictions before changing any result path.
2. Collect H once per source pair; run reconstruction/ridge fits on CPU.
   Existing-source fitting and diagnostics should precede new training.
3. Validate raw-fit transport/reload/BN on one pair; time one end-to-end
   evaluation at each CIFAR width, then run the fixed 627-row grid plus
   30-row moment diagnostic. Reuse verified cached rows, not matching jobs.
4. Validate the ordinary ResNet adapter, time one real epoch and one merge
   path, record budget, then train/evaluate the ordinary cohort. At most
   two A100s in total with invalid-dependency cancellation. Do not submit
   an unbounded ridge x source-width x normalization x architecture sweep.

No duration/SBU estimate for the new ordinary training or evaluation grid
is claimed before timing. The prior ×4 group matcher was expensive; this
study freezes its existing partitions and does not repeat that search.

Required artifacts: frozen manifest/configs/source+code+statistics hashes;
F/B/H image IDs and overlap assertions; raw/sym moment discrepancy; every
initial/fitted map and solver diagnostic; condition-level predictions,
requested classification tables and paired changes; machine-readable
CSV/JSON; standalone ridge/held-out reconstruction plots; actual elapsed
times, strict reload and transport controls. Preserve all failed
diagnostics and report different view protocols/BN conditions separately.

## Interpretation agreed before results

- Similar gains across neighboring ridge values support a robust default;
  a sharp optimum or strong seed-specific sensitivity must be reported.
- Lower H error supports reconstruction beyond the fit images. Lower F
  error alone is insufficient, and lower H error need not improve accuracy.
- Similar raw and symmetrized scalar results support a generic fitting
  interpretation. Symmetry-dependent gains narrow the scope of the claim.
- Ordinary ResNet improvements across pairs support portability; failure
  limits the proposed scalar extension without invalidating the observed
  equivariant-merging results.
- All comparisons are paired with unchanged match decisions. We seek
  evidence that fitting contributes, not a guarantee of beating every
  baseline at every layer, ridge, dataset or initialization.

Do not tune the protocol on H or test data. Keep the current fixed default
visible even if another grid point scores higher. Any revised default,
additional architecture or gradient fine-tuning is a new declared study.

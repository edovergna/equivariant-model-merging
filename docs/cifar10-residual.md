# CIFAR-10 residual merging: frozen setup

Prepared 2026-11-06 on `main`. The first two source pairs are now submitted
(details below); the completed first pair's depth comparison is also submitted.
Broader training and merging remain unsubmitted. This extends the
current six-block residual experiment to RGB natural images and adds an
unrestricted reconstruction-fitted scalar ZipIt control. It is our controlled
small architecture, not a reproduction of the authors' large CIFAR WRN.

## Data and architecture

- CIFAR-10: 50,000 development images, with a fixed stratified 45,000/5,000
  training/validation split (seed 20261001). The official 10,000-image test
  set is reserved for evaluation of frozen candidates.
- Task A: labels 0–4 (airplane, automobile, bird, cat, deer). Task B: 5–9
  (dog, frog, horse, ship, truck). Heads predict five local class labels.
  There are 22,500 training and 2,500 validation examples per task.
- Five prescribed independent pairs: source seeds `(r, 10000+r)`, `r=0..4`.
  This is ten trained specialists, not 25 cross-pair combinations.
- RGB input is three trivial C4 fields. A centred tensor bilinear resize
  32→33 (FP64 interpolation weights, FP32 output) preserves the rotation centre; preprocessing commutation with all
  quarter turns is checked. One-sided padding would shift this centre.
- Retain the existing circular mask, 5×5 lifting stem, six preactivation
  residual blocks, four identity shortcuts and two preactivated 1×1
  projection shortcuts. Hidden widths remain 6/12/24 regular fields, or
  24/48/96 scalar coordinates. Spatial grids are 33→17→9.
- Native source readout remains group/spatial mean and a five-class linear
  head. Fully merged models use one backbone, shared final BN/ReLU/spatial
  mean and two transported linear heads; partial models retain suffixes.

## Training recipe and provenance

The pinned author experiment repository is
[`QUVA-Lab/e2cnn_experiments` at `0c8f275be0361367c52d2d268471ac32f39fe3f3`](https://github.com/QUVA-Lab/e2cnn_experiments/tree/0c8f275be0361367c52d2d268471ac32f39fe3f3).
Inspected files: `experiments/cifar_single.sh`, `experiments/experiment.py`
and `experiments/datasets/cifar10/data_loader_cifar10.py`.

Use their SGD recipe: 200 epochs, batch size 128, initial LR 0.1, momentum
0.9, weight decay 0.0005. Multiply LR by 0.2 after each completed 60 epochs,
so epochs 61/121/181 start at 0.02/0.004/0.0008. No Nesterov or early stop.
Normalize RGB with means `[125.3,123.0,113.9]/255` and standard deviations
`[63.0,62.1,66.7]/255`. Source training uses their default random 32×32 crop
with four-pixel padding and horizontal flip; no AutoAugment or Cutout.

Our explicit deviations: the existing smaller all-regular C4 architecture,
centred 33×33 input, circular mask, additional uniform C4 augmentation,
five-class specialist tasks, fixed stratified 10% validation holdout and
minimum own-task validation CE checkpoint selection over four C4 actions.
Keep the current source initialization rather than the upstream `--deltaorth` flag.
We do not evaluate test data every epoch. Validation/calibration transforms
have no random crops or flips. Original grayscale configs/defaults are retained.

Run a one-epoch timing job and the two-source pilot before committing compute
to eight additional sources. Review convergence/history on validation; no
duration or SBU estimate is claimed before measuring the timing job.

## Merging and the additional scalar control

All candidates use identical source checkpoints, balanced training-only
calibration indices, target scalar width, ridge `1e-4` and BN reset budget.
Statistics use 1,024 images, all four C4 actions and 512 shared spatial samples
per batch/action; BN reset uses 4,096 training images. Labels select balanced
task subsets but do not enter similarity or reconstruction fitting.

Evaluate prefixes of one block, two blocks and the full six-block backbone.
Stream matching uses output activations. A single stream map is tied through
each identity-connected stage; branch-hidden maps are independent. Branch
statistics/maps are held fixed across depths. Full-stage-one maps at depth
two are reused by the fully merged model. No input/output location search.

Four candidate constructions are saved:

| ID | Partition selection | Coefficients | Normalization |
|---|---|---|---|
| `official_scalar` | Unmodified pinned official ZipIt matcher | Original mean/copy maps, including its epsilon | Scalar BN |
| `scalar_fit_full` | **Same frozen official scalar partition** | Unrestricted anchored reconstruction fit | Scalar BN, initialized with original official mean map |
| `regular_equal` | Regular-only group-closed Ward | Canonical regular mean/copy maps | Orbit-tied BN |
| `regular_full` | **Same frozen regular partition** | Equivariant anchored reconstruction fit | Orbit-tied BN, initialized with regular equal map |

`regular_full` is the primary Equivariant ZipIt; `regular_equal` is a separate
ablation. The official matcher is revision
`1b6ca40ba7fa6203b3bb5511d404f756d3274372`, alpha 0.3, beta 1.0.
This is the official matcher with our audited preactivation residual adapter,
not an unchanged execution of the paper's ResNet graph.

For either fitted method, let `U0` be the binary copying matrix for its frozen
partition and `M0 = (U0 / column_counts)^T` its exact averaging map. With the
same group-averaged uncentered source second moment `Q`, compute

```text
B = (I - U0 M0) Q M0^T (M0 Q M0^T + lambda I)^(-1)
U = U0 + B
M = pseudoinverse(U)
lambda = max(1e-4 * trace(M0 Q M0^T) / merged_width, 1e-12)
```

`common.reconstruction.fit_decoder` implements both fits. The scalar baseline's
original epsilon-normalized `M` stays untouched; only its fitted variant uses
exact cluster means as the regression anchor. Both scalar variants initialize
BN affine parameters with the original official map. Both regular variants
use the regular equal map. Statistics are reset on the same training subset.
There is no head fitting, gradient-based merge training or test-label fitting.

For regular maps, group-averaged `Q` and intertwining `M0,U0` make the fitted
maps intertwiners; the full-group, canonical regular, rank, pseudoinverse and
identity-row coefficient checks remain mandatory. ReLU and orbit BN respect
the assigned canonical permutation action. Arbitrary dense maps are not
commuted through nonlinearities. We build each shared operator explicitly.

For scalar maps, the partition need not intertwine any compatible action;
the same fitting objective **does not guarantee equivariance**. We measure
invariance rather than enforce it. This control separates reconstruction
fitting from unmodified scalar ZipIt. Comparing the scalar and regular fits
still changes the matching rule and symmetry constraints together; it does
not isolate the causal contribution of symmetry alone.

## Evaluation and artifacts

### First-pair results

GPU gate `28944366` and comparison `28944367` completed successfully in
2:28 and 2:54. All 14 saved prediction rows, source hashes, 14 fitted scalar
maps and 28 regular maps independently verify. Validation has 5,000 images,
four C4 actions and 500 examples per class. No test evaluation or head
refitting. The first source pair is A0/B10000; there is no seed SD yet.

| Shared blocks | ZipIt Avg / Joint (%) | Fitted ZipIt Avg / Joint (%) | Equivariant ZipIt Avg / Joint (%) | Eq invariance MSE | FLOPs (G) |
|---|---:|---:|---:|---:|---:|
| 1 | 89.93 / 72.38 | 92.13 / 76.49 | 91.92 / 76.66 | 3.88e-13 | 0.324 |
| 2 | 87.08 / 69.33 | 90.98 / 74.67 | 90.28 / 74.84 | 3.65e-13 | 0.303 |
| 6 | 58.67 / 36.91 | 69.34 / 46.04 | 43.58 / 25.66 | 1.53e-12 | 0.179 |

Partial regular merging is close to the fitted scalar control (0.21/0.70 pp
lower task mean; 0.17 pp higher joint) while retaining symmetry. Fully shared
regular merging is substantially below both scalar controls on this pair.
The regular equal-mean ablation scores 89.20/84.04/45.88% Avg across depths;
fitting improves partial merging but does not recover full-sharing performance.
Individual source cost is 0.173G and the pair 0.347G; candidate cost is equal
across methods at each depth, saving 6.56/12.71/48.46% versus both sources.
The full five-row tables, predictions, checkpoints and independent audit are
under `results/stage3/residual_cifar10_c4/merge_20261106T134015Z/seed_0/`
(`report.md`, `results.json`, `verification.json`).

### Frozen-map loss localization

Completed jobs `28944907`/`28944908` (0:0, 0:38/1:15). One first source
pair, full development validation; maps and matching frozen. Results:

| Blocks / final readout | ZipIt Avg (%) | Fitted ZipIt Avg (%) | EqZipIt Avg (%) | EqZipIt Joint (%) |
|---|---:|---:|---:|---:|
| 2 / source suffix | 87.08 | 90.98 | 90.28 | 74.84 |
| 3 / source suffix | 74.95 | 86.53 | 82.96 | 64.28 |
| 4 / source suffix | 71.64 | 84.65 | 80.42 | 61.12 |
| 5 / source suffix | 62.36 | 74.24 | 67.08 | 45.38 |
| 6 / source BN/ReLU | 58.99 | 69.35 | 43.22 | 25.22 |
| 6 / shared BN/ReLU | 58.67 | 69.34 | 43.58 | 25.66 |

The first substantial regular drop is block 3 (-7.32 pp), the first projection
and stage-map change. The largest drop is block 6 (-23.86 pp), which has an
identity shortcut. Holding backbone weights/running moments exactly fixed,
retaining both source final BNs/ReLUs does not recover accuracy; sharing
that final readout changes mean by only +0.36 pp. Invariance stays numerical.

Training-only component errors identify block 6 first BN/ReLU as a stronger
local lead than the final readout. Errors below are source-reconstruction
SSE divided by source feature energy, on 128 images/four C4 actions:

| Block-6 feature | Regular map-only | Regular single-block | Regular propagated | Fitted-scalar single-block |
|---|---:|---:|---:|---:|
| Incoming stream | 0.273 | 0.273 | 0.548 | 0.226 |
| First BN | 0.270 | 2.053 | 2.768 | 0.427 |
| First ReLU | 0.347 | 3.772 | 4.088 | 0.883 |
| Residual sum | 0.136 | 0.784 | 0.955 | 0.347 |

Even source-forced input leaves a large local normalization/nonlinearity
mismatch. The map-only BN-output errors are close across methods (regular
0.270, scalar 0.256), while actual transported normalization is much worse
for regular fit. These diagnostics do not prove BN alone causes the task
loss: denominators differ across feature sites and ReLU/linear transport
also interact. They motivate a focused block-6 first-BN intervention with
fixed maps/convolutions, rather than changing matching again. A full
transported equivariant affine evaluation-normalization map and an
orbit-tied affine reconstruction fit are candidate controls, not completed
experiments. No new job submitted during this results check.
Independent saved-artifact audit passes: twenty prediction rows recomputed,
six cached rows unchanged, both source hashes verified, maps bitwise frozen,
four two-block anchors reproduced, twenty transitions and 110 component-error
rows checked. All paired six-block backbone state matches exactly (1,622,640
tensor entries across the four methods). The run's `verification.json` records
this; verification did not perform new model inference.

Plain-ZipIt follow-up: plain scalar accuracy was measured at all depths, but
the initial component probes covered only the two fitted methods. The
0.427 BN1 error above belongs to fitted scalar. Added the missing plain
probe from the saved checkpoint and recomputed both fitted controls on CPU,
with the identical 128 training examples/four actions and no BN reset/fitting:

| Method | Block-6 BN1 map-only | BN1 single-block | First ReLU single-block | Residual-sum single-block |
|---|---:|---:|---:|---:|
| Plain ZipIt | 0.333 | 0.438 | 0.601 | 0.472 |
| Fitted scalar ZipIt | 0.256 | 0.427 | 0.883 | 0.347 |
| Equivariant ZipIt | 0.270 | 2.053 | 3.772 | 0.784 |

Both fitted CPU probes agree with their earlier GPU values to maximum
absolute ratio differences 1.18e-7/8.46e-7. Files, report and verification
are in the localization run's `component_controls_cpu/`. Plain ZipIt loses
12.13 pp at block 3, more than our 7.32 pp; at block 6 it loses only 3.37 pp,
compared with our 23.86 pp. Thus the distinctive failure to target is the
additional block-6 collapse, rather than treating every depth loss as specific
to equivariant merging. The BN/ReLU source-forcing mismatch persists against
both scalar controls. No GPU job or training was submitted for this probe.

Coefficient audit (read-only, no new inference): write each source evaluation
BN as D x+b. For z=M x and reconstruction x approximately U z, the encoded
affine transport is (M D U) z+M b. A disjoint mean/copy partition gives a
diagonal M D U; the actual averaged-gamma/stat-reset heuristic can still
differ from that diagonal. Dense fitted maps can also induce off-diagonal
mixing. Block-6 BN1 comparison:

| Method | Off-diagonal norm / full transported norm | Current BN matrix error / transported norm | Diagonal-scale relative error | Bias relative error |
|---|---:|---:|---:|---:|
| Plain ZipIt | 0.000 | 0.482 | 0.482 | 0.597 |
| Fitted scalar | 0.048 | 0.482 | 0.480 | 0.530 |
| Regular equal mean | 0.000 | 0.563 | 0.563 | 1.077 |
| Regular full fit | 0.125 | 0.916 | 0.915 | 1.119 |

Matrix norms are Frobenius; diagonal/bias norms are Euclidean relative to
their transported targets. The larger regular-full mismatch is mostly in
the diagonal coefficients, so a claim that missing cross-channel terms alone
explain the gap would overstate the evidence. Both fitted methods have dense
maps; the chosen partitions, fitted coefficients and normalization differ.
Correcting only the transported diagonal and bias is therefore an informative
first control, alongside the full affine transport. Neither guarantees task
recovery or ReLU compatibility. A regular-intertwining transported affine
map has orbit-tied diagonal/bias, so this correction can retain the canonical
group action. Files are `component_controls_cpu/bn_affine_audit.json` and
`bn_affine_audit.md` under the localization result directory.

The user authorized locating the first major equivariant loss after the
completed first-pair comparison. The `localize` command reuses its **exact
nine full-backbone maps**, source checkpoints and training calibration indices;
it performs no matching, coefficient fitting, source training or head fitting.
Unfitted and fitted scalar, regular equal and regular full remain paired controls.

| Shared blocks | New operation relative to previous depth | Remaining source computation |
|---|---|---|
| 2 | Reproduce the saved two-block anchor | Blocks 3–6 and final readout |
| 3 | First width-changing projection block; stage-2 map becomes active | Blocks 4–6 and final readout |
| 4 | Second stage-2 identity block | Blocks 5–6 and final readout |
| 5 | Second width-changing projection block; stage-3 map becomes active | Block 6 and final readout |
| 6, decoded readout | Last identity block | Two source final BN/ReLU/pool/head readouts |
| 6, shared readout | Final BN/ReLU shared; decoder absorbed in head | Two transported linear heads only (cached baseline) |

For each prefix, delete all consumed source convolutions and decode into each
retained suffix **before** its first BN/ReLU. Reuse the full-backbone adapter's
literal transported identity/projection shortcuts; projections consume the
shared preactivation. Blocks 3/5 also introduce the next frozen stream map,
so a drop there alone cannot identify the shortcut as its cause.

The final-readout comparison holds all stem/block weights and BN running
moments exactly equal to the completed fully shared checkpoint. The decoded
six-block model retains source final BN/ReLU and resets those statistics on
training data. The fully shared result is cached from the verified reference.
This isolates the final readout construction from changes to backbone state.
With the full calibration budget, re-estimated prefix moments must already
agree with the reference before the exact copy. Two-block predictions must
reproduce the saved full-validation anchor for every method.

For fitted scalar and fitted regular candidates, training-only diagnostics
use 128 images and four C4 actions. At the stem and each block's incoming
stream, first BN, first ReLU, first convolution, second BN, second ReLU, main branch, shortcut
and residual sum, record three source-reconstruction errors:

1. **Propagated:** decode the actual merged feature with its frozen `U`.
2. **Single-block:** supply this block with `M [source_A_input; source_B_input]`,
   then run its existing transported weights/calibrated BN and decode its
   output. This removes distortion inherited from earlier merged blocks.
3. **Map-only:** reconstruct the corresponding natural source feature as
   `U M x`, without running merged operators.

Errors are summed squared differences divided by target feature energy,
with raw sums/counts also saved. A large propagated error and small
single-block error points toward accumulation; a large single-block error
identifies a local representation mismatch to investigate. These are feature
diagnostics, not proof that a component causes a particular accuracy drop.

CPU validation: 26 residual tests pass, including all 15 uncompressed/oracle
prefix controls, both projection boundaries, a zero-error uncompressed
component trace, exact readout-control backbone state and synthetic end-to-end
localization. Real CIFAR tiny-source preflight also passes at
`results/stage3/residual_cifar10_c4/cpu_localize_preflight_20261106_v2/`, including
reproduction of the previous two-block logits. Tiny metrics are not findings.
The full run adds twenty measured candidate rows and reuses two source and
four fully shared rows, with transitions and component diagnostics alongside.

Prepared dispatcher stages: `check-localize` and `localize`, each requiring
`CIFAR_REFERENCE_TAG=20261106T134015Z` and array index zero for this first pair.
Submitted 2026-11-06 after validation: gate **28944907**, then full
**28944908** on success. Run tag `20261106T141351Z`, implementation `4d49e2f`;
one A100 at a time for the chain, limits 20/30 minutes, invalid-dependency
cancellation. Both accepted with the low-budget scheduler warning. Receipt:
`results/stage3/cifar10_localize_launch_20261106T141351Z/submission.json`.
Full output: `results/stage3/residual_cifar10_c4/localize_20261106T141351Z/seed_0/`.
Each fitted-method component report has 55 sites (BN and ReLU measured
separately), with raw energies/counts and all three error definitions.

### Normalization intervention

Completed first-pair result: jobs `28997522`/`28997523` both completed 0:0
(0:37/0:34). Neither correction recovers predictive performance:

| Method | Baseline Avg / Joint (%) | Diagonal Avg / Joint (%) | Full affine Avg / Joint (%) |
|---|---:|---:|---:|
| ZipIt | 58.67 / 36.91 | 44.22 / 26.12 | 44.22 / 26.12 |
| ZipIt + reconstruction fit | 69.34 / 46.04 | 61.97 / 38.10 | 63.04 / 38.80 |
| Regular equal mean | 45.88 / 26.20 | 31.30 / 12.98 | 31.30 / 12.98 |
| Equivariant ZipIt | 43.58 / 25.66 | 37.90 / 22.24 | 37.16 / 22.62 |

The expected affine targets are implemented and all non-target state is
unchanged. Regular symmetry remains numerical. Feature approximation does
improve, including at the actual propagated block output:

| Regular-full feature error | Baseline | Diagonal | Full affine |
|---|---:|---:|---:|
| BN1, source-forced | 2.053 | 0.280 | 0.273 |
| First ReLU, source-forced | 3.772 | 1.372 | 1.315 |
| Block output, source-forced | 0.784 | 0.603 | 0.594 |
| Block output, propagated | 0.955 | 0.807 | 0.800 |

These are source-reconstruction SSE/source feature energy on 128 training
images/four actions; task accuracies use 5,000 validation images. Better
reconstruction of these features is insufficient to recover classification.
Do not describe the coefficient audit as proving the source of the accuracy
gap or T=M D U as an exact predictive correction under compression. This
single-site intervention leaves downstream normalization calibrated to the
previous network. A matched selective downstream-statistics reset is a
possible next control, and ReLU/map compatibility remains unresolved.

Independent artifact verification passes twelve prediction rows, four
baseline reproductions, eight affine targets, two copy-map equivalences,
5,405,948 unchanged tensor entries and 108 component-error rows. Source hashes
and frozen maps match. Full affine adds 1,492,992 FLOPs (180,143,760 total),
while diagonal stays at baseline 178,650,768. Source rows are unchanged.
All requested five-row tables and diagnostic files are in
`results/stage3/residual_cifar10_c4/normalization_20261108T140034Z/seed_0/`.
No test evaluation or follow-up job submission during this check.

Authorized 2026-11-08. The `normalization` command targets **block 6 first BN**
in each saved fully shared candidate from the first-pair benchmark. It uses
the completed localization reference to verify source hashes, config,
calibration and frozen map identity. This tests the compact single-backbone
model; no source nonlinear suffix is retained.

Four method controls (plain scalar, fitted scalar, regular equal and regular
full) each receive three predeclared conditions, twelve candidate rows total:

| Condition | Targeted operation | State retained |
|---|---|---|
| `baseline` | Original calibrated BN | Entire saved model |
| `transported_diagonal` | Correct gamma/beta to implement diag(T) z+t | Cached BN mean, variance, counter; every non-target tensor |
| `transported_full` | Frozen 1x1 affine operation T z+t | Every non-target tensor |

For source evaluation BN, concatenate diagonal scales
`a=gamma/sqrt(var+eps)` and offsets `b=beta-a*mean` across both sources.
With the saved maps, `T=(M*a[None,:])@U`, `t=M@b`. For diagonal correction:

```text
gamma_new = diag(T) * sqrt(cached_var + eps)
beta_new  = t + diag(T) * cached_mean
```

Running moments are unchanged. This realizes the selected diagonal affine
target; it does not estimate new variances or fit labels. The full condition
stores T and t as fixed buffers and counts the additional 1x1 matrix operation
in FLOPs. It represents frozen evaluation-BN transport, not training-mode BN.

The source affine scales commute with their source action and source offsets
are invariant. Intertwining M/U therefore make T commute with the merged
action and t invariant. With permutation actions, diag(T) also commutes and
its coefficients are orbit-tied. A roundoff-only Reynolds projection is checked
before storing regular targets. Source regular fields, ReLU, convolutions,
residual maps, final BN and task heads stay unchanged. No parameter outside
`blocks.5.bn1` may change. Diagonal intervention additionally preserves every
target BN buffer. There is no downstream recalibration in this first test.

Both transported conditions rely on the approximation `source_x ≈ U z`;
better coefficient agreement alone does not guarantee better feature errors
or accuracy. A negative result would not by itself rule out downstream
distribution adaptation or nonlinear compatibility as additional problems.

Every baseline must reproduce its stored predictions. Mean/copy maps give
diagonal T, so full and diagonal conditions must agree numerically for plain
scalar and regular equal controls. Check affine targets, exact frozen state,
strict reload and hidden/output symmetry. Report all declared conditions,
including regressions; predictive gain is not a validity gate.

Evaluation uses the same 5,000 validation images/four C4 actions. Each
condition gets the requested Model A/B, ZipIt, fitted ZipIt and Equivariant
ZipIt table; equal-mean controls remain JSON ablations. Nine feature sites
inside block 6 are probed on 128 training images/four actions using the same
map-only, source-forced and propagated reconstruction definitions. Coefficient
construction uses only source BN state and saved maps; no matching or fitting
is repeated and test data is untouched.

CPU validation: 28 residual tests pass, including nonzero source affine
scales/offsets, orbit tying, unchanged running moments, full affine symmetry,
unequal copy clusters, source/oracle recovery, reload and end-to-end frozen
comparison. Real CIFAR tiny-source preflight:
`results/stage3/residual_cifar10_c4/cpu_norm_preflight_20261108/`.
Full-width trained-source CPU gate also passes twelve conditions/eighteen
controls at `results/stage3/residual_cifar10_c4/cpu_norm_trained_check_20261108/`.
It reproduces cached baseline logits on 32 validation images and checks all
nine component sites per condition. These small scores are not performance
estimates and do not select a correction variant.
Prepared job stages `check-normalization` and `normalization` use
`CIFAR_REFERENCE_TAG=20261106T141351Z` and first-pair array index zero.
Submitted 2026-11-08 after CPU validation: gate **28997522**, then full
**28997523** on success; tag `20261108T140034Z`, code `ec9a657`. One A100
at a time, 20/30-minute limits and invalid-dependency cancellation. Both
accepted with the scheduler's low-budget warning. Receipt:
`results/stage3/cifar10_normalization_launch_20261108T140034Z/submission.json`.
Full result path:
`results/stage3/residual_cifar10_c4/normalization_20261108T140034Z/seed_0/`.

### Selective downstream calibration

Authorized 2026-11-08 after the negative single-site intervention. The next
test loads all twelve saved conditions from
`normalization_20261108T140034Z/seed_0` and updates only the running mean,
variance and batch counter in **block 6 BN2, then final BN**. Each of plain
ZipIt, fitted scalar, regular equal and regular full has baseline/diagonal/
full-affine conditions. Baselines receive exactly the same recalibration;
compare corrections against that matched baseline as well as their own
frozen-statistics result. Do not infer benefit from only one of these contrasts.

Use the unchanged balanced 4,096 training images, deterministic transforms
and all four C4 rotations. Keep the entire network in evaluation mode while
collecting each site's input sums/squares in FP64. Pool images and spatial
positions, plus orientation coordinates within each regular field for the
orbit-tied banks. Set the pooled mean and unbiased pooled variance
`(sum_sq - sum*mean)/(count-1)`; counters record forward calls. Update BN2
before a second pass estimates final-BN moments on the updated network.
This differs explicitly from the original simultaneous training-mode BN
reset, avoiding batch-mode upstream normalization during this intervention.
The estimator change applies equally to baselines and corrections.

All learned affine coefficients, including the block-six BN1 correction,
all earlier statistics, maps, convolutions, residual paths and task heads
stay bitwise fixed. No optimization, rematching, decoder fitting or labels
enter the moments. Orbit tying and the canonical regular action are retained.
Test data stays untouched. The full 5,000-image validation/four-action
comparison reports the requested five-row tables for each condition, the
equal-mean ablation, before/after accuracy, invariance, actual FLOPs and nine
block-six feature errors on 128 training images. No accuracy improvement is
required for a validity pass.

The existing `normalization` command now accepts `--recalibrate-downstream`;
its reference must then be a completed frozen-statistics normalization study.
Job stages `check-downstream` and `downstream`, array index zero, use
`CIFAR_REFERENCE_TAG=20261108T140034Z`. The small GPU gate uses 128 training
images and 32 validation images, then the full comparison runs only on
successful gate completion. Jobs never submit additional follow-ups.
Unit/integration checks cover exact pooled moments, sequential evaluation
semantics, uneven calibration batches, frozen affine/upstream state, source
and map identity, strict reload, symmetry and all twelve conditions.
All 29 residual tests pass; the end-to-end benchmark/localization/correction/
downstream-calibration integration was also rerun after the final provenance
checks. Shell syntax and whitespace checks pass. Tiny synthetic scores are
execution checks only and do not select variants.

Submitted after validation: GPU gate **29000062**, full comparison
**29000063** with `afterok:29000062` and invalid-dependency cancellation.
Tag `20261108T163125Z`, implementation commit `e0258ea`; one A100 at a
time, 20/30-minute limits. Both accepted with the low-budget scheduler
warning. Receipt, exact commands and source/condition/code hashes:
`results/stage3/cifar10_downstream_launch_20261108T163125Z/submission.json`.
Full output:
`results/stage3/residual_cifar10_c4/downstream_20261108T163125Z/seed_0/`.
Both jobs completed 0:0 (gate 0:38, full 0:48). First-pair full validation
over four C4 actions:

| Method | Recalibrated baseline Avg / Joint (%) | Diagonal + recalibration Avg / Joint (%) | Full affine + recalibration Avg / Joint (%) |
|---|---:|---:|---:|
| ZipIt | 58.77 / 36.94 | 57.88 / 36.01 | 57.88 / 36.01 |
| ZipIt + reconstruction fit | 69.23 / 46.01 | 70.74 / 46.03 | 70.78 / 46.37 |
| Regular equal mean (ablation) | 45.90 / 26.20 | 48.70 / 28.34 | 48.70 / 28.34 |
| Equivariant ZipIt | 43.56 / 25.74 | 52.70 / 32.54 | 53.02 / 33.92 |

Full-affine transport plus downstream calibration, with original sources:

| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |
|---|---:|---:|---:|---:|---:|---:|
| Model A | 0.173 | 45.66 | 91.32 | 0.00* | 45.66 | 2.71e-13 |
| Model B | 0.173 | 47.48 | 0.00* | 94.96 | 47.48 | 1.89e-13 |
| ZipIt | 0.180 | 36.01 | 51.56 | 64.21 | 57.88 | 3.25e-01 |
| ZipIt + reconstruction fit | 0.180 | 46.37 | 66.62 | 74.94 | 70.78 | 1.77e-01 |
| Equivariant ZipIt | 0.180 | 33.92 | 54.60 | 51.44 | 53.02 | 1.19e-12 |

Starred zeros mean absent other-task heads. The same full-affine/downstream
procedure is applied to all three merged rows. Full affine costs 180,143,760
FLOPs; baseline/diagonal costs 178,650,768. These counts exclude pointwise
operations and are not latency measurements.

Regular full gains **9.46 pp task Avg / 8.18 pp Joint** over the matched
recalibrated baseline. Its full-affine condition rises **37.16→53.02%**
when downstream moments are adapted, while baseline recalibration alone
changes **43.58→43.56%**. Thus the previously negative correction becomes
useful in combination with downstream calibration. Scalar controls still
perform better, and this is one development-validation source pair. The
two downstream sites were updated together; the experiment does not isolate
their individual contributions. No conclusion about other seeds or test
performance follows.

Feature MSE is still not a predictive proxy: regular full's source-forced
block-output error improves 0.594→0.581 with downstream recalibration, while
the propagated error worsens 0.800→0.857, despite the classification gain.
BN1/source-forced error stays 0.273 because its coefficients and inputs
are fixed. This prevents attributing the accuracy recovery to uniform
feature reconstruction improvement.

Independent saved-artifact audit passes all twelve prediction rows (5,000
images, four actions, 500 examples per class), source/parent/implementation
hashes, map identity, unchanged affine targets, 5,440,772 frozen tensor
entries and 72 allowed statistics tensors. Calibration counters and pooled
sample counts match 4,096 images/four actions at both sites. All 108 component
ratios, two copy-map equivalences, structured symmetry checks and FLOPs
verify. No fresh forward pass, test evaluation or new jobs during this check.
See the full run's `verification.json` and `report.md`.

### Reporting convention

Primary tables now have five rows: **Model A, Model B, ZipIt,
ZipIt + reconstruction fit, Equivariant ZipIt**. Keep columns **FLOPs (G),
Joint (%), Task A (%), Task B (%), Avg (%), Invariance error**. Aggregate all
five completed prescribed pairs using means and sample SD. Equal-mean ablation
and per-pair/map diagnostics remain in JSON.

Task-aware accuracy uses the correct task head. Joint accuracy uses the
existing official per-head softmax/+2 convention over all ten labels. Source
specialists have no other-task head: mark its 0% as `head absent`, not transfer
accuracy. Source rows use original selected checkpoints. All merges receive
the same training-only BN reset. Report supported-task probability invariance
MSE separately from hidden equivariance. FLOPs include explicit boundary/skip
maps and both emitted heads; they exclude pointwise work and are not latency.

Every run verifies native/export equivalence, uncompressed/oracle recovery,
automatic duplicate matching, saved-model strict reload and full-validation
uncompressed logits. Full models must have no retained source backbones or
runtime decoder. Scalar and structured variants share the transport code.
Scalar fitting must improve its local reconstruction objective; predictive
improvement is an experimental question.

The `benchmark` command is also usable with the existing MNIST/Fashion residual
configs/checkpoints, so the new scalar control can be added there without
source retraining or overwriting historical results.

Test evaluation requires a completed full validation reference with identical
config, source hashes and calibration indices. It loads the saved maps from
that reference, recalibrates only on training data and performs no test-driven
selection. Validation and test summaries are separate.

Files:

- Config: `configs/cifar10/stage3_residual_c4.json`.
- Job dispatcher: `jobs/stage3_residual_cifar10.sh` (never submits follow-ups).
- Source runner: `experiments.mnist.residual`.
- Merge/summary runner: `experiments.mnist.residual_merging`.
- Sources: `results/stage3/residual_cifar10_c4/sources/`.
- Per-pair runs: `.../merge_<tag>/seed_<r>/` with maps, activation moments,
  prediction tensors, checkpoints, protocols, checks and tables.

## Submission record and prepared commands

First-pair merging update: both 200-epoch sources finished successfully.
Selected checkpoints score A0 91.32%, B10000 94.96% own-task validation
accuracy; full training took 21:38/23:04. Submitted trained GPU gate
**28944366** and, after success, depth comparison **28944367**. Tag
`20261106T134015Z`; receipt
`results/stage3/cifar10_merge_launch_20261106T134015Z/submission.json`.
Compare all four candidate methods at one/two/six shared blocks on the same
first pair, using full 5,000-example validation, four C4 actions, fixed
training-only calibration/BN reset and original transported heads. No head
refitting or test evaluation. Only one merge A100 runs at a time; limits
20 minutes for the gate and 30 for the full run. The scheduler accepted both
with its low-budget warning. Results will be under
`results/stage3/residual_cifar10_c4/merge_20261106T134015Z/seed_0/`.
No second-pair merge or remaining source training is automatically scheduled.

Submission update, 2026-11-06: GPU checks **28943796**, then one-epoch timing
**28943797**, then training array **28943800**, indices 0–3 with concurrency
two. This trains A seeds 0/1 and B seeds 10000/10001 (four models). The
training array waits for successful timing, which waits for successful checks;
invalid dependencies cancel downstream jobs. Source wall limit is two hours
per task, a conservative limit rather than an estimate. No merges or sources
for replicates 2–4 were submitted at that point. The first-pair merge was
subsequently authorized above. All submissions were accepted with a
low-budget scheduler warning. Receipt/config/source-code hashes and exact
commands: `results/stage3/cifar10_training_launch_20261106T130623Z/submission.json`.
Do not resubmit the illustrative commands below while these jobs exist.

CPU verification: 25 residual tests pass, plus 27 planar tests (one CUDA-only
skip) and 13 task-study tests. A real-data preflight under
`results/stage3/residual_cifar10_c4/cpu_preflight_20261106/` passes default-width
source checks, one-epoch tiny-width source training, all twelve merge/depth
conditions and aggregation. Synthetic integration separately checks frozen-map
test evaluation. Tiny-run accuracies are not benchmark findings. GPU timing,
full source convergence and full-width trained merging remain to be run.
Independent saved-artifact verification recomputes all 14 scalar fitted maps
exactly, audits 28 regular maps, verifies source hashes and fixed branch maps,
and confirms equal candidate FLOPs at each depth. Full-head intertwiner error
is at most 1.50e-8; preprocessing quarter-turn error on 16 real images is
3.58e-7. See the preflight's `verification.json`.

Run from repository root. The local data setup downloads/verifies the official
archive and records counts/split; repeating it uses a new output directory.

```bash
python -m experiments.mnist.residual prepare \
  --config configs/cifar10/stage3_residual_c4.json \
  --output-dir results/stage3/residual_cifar10_c4/data_setup

sbatch --export=ALL,CIFAR_STAGE=check jobs/stage3_residual_cifar10.sh
sbatch --export=ALL,CIFAR_STAGE=time jobs/stage3_residual_cifar10.sh

# After checks/timing: choose wall time from the measurement, with headroom.
sbatch --array=0-1%2 --time=02:00:00 \
  --export=ALL,CIFAR_STAGE=train-pilot jobs/stage3_residual_cifar10.sh

# After reviewing pilot convergence; these are exactly eight new sources.
sbatch --array=2-9%2 --time=02:00:00 \
  --export=ALL,CIFAR_STAGE=train jobs/stage3_residual_cifar10.sh

# Once both sources for pair zero exist, run a small trained integration gate.
sbatch --array=0 --export=ALL,CIFAR_STAGE=check-merge \
  jobs/stage3_residual_cifar10.sh

# After all sources and the merge gate succeed, select a persistent run tag.
sbatch --array=0-4%2 --time=00:30:00 \
  --export=ALL,CIFAR_STAGE=merge,CIFAR_RUN_TAG=cifar_validation_v1 \
  jobs/stage3_residual_cifar10.sh

# After all five comparisons; CPU-only aggregation checks source hashes/cohort.
sbatch --partition=rome --gpus=0 --cpus-per-task=2 --mem=8G --array=0 \
  --export=ALL,CIFAR_STAGE=summarize,CIFAR_REFERENCE_TAG=cifar_validation_v1 \
  jobs/stage3_residual_cifar10.sh

# Later: evaluate every frozen condition on test, without selecting a winner.
sbatch --array=0-4%2 --time=00:30:00 \
  --export=ALL,CIFAR_STAGE=test,CIFAR_RUN_TAG=cifar_test_v1,CIFAR_REFERENCE_TAG=cifar_validation_v1 \
  jobs/stage3_residual_cifar10.sh
```

The two-hour source limit above is a conservative placeholder, not a duration
estimate. No scheduler dependency or submission is created by writing these
commands; submit only after each stated prerequisite has been checked.

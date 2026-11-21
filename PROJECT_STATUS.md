# Project status

Updated 2026-11-10. Specification: [project brief](EQUIVARIANT_MERGING_BRIEF.md).
Detailed stage gates and qualifications: [research plan](docs/research-plan.md).

## Current objective

Compare group-aware and scalar merging on independently initialized,
separate-task small C4/D4 CNNs, then add residual connections and eventually attention. Isolate one source
of error at a time. Equivariance, function preservation, performance retention
and actual compactness are separate checks.

## Active stages

Default user-facing classification tables (requested 2026-11-06) begin with
**Model A, Model B, ZipIt, Equivariant ZipIt**. The subsequently requested
reconstruction control adds **ZipIt + reconstruction fit** between ZipIt and
Equivariant ZipIt in new comparisons; historical four-row results remain intact. Columns, in order:
**FLOPs (G), Joint (%), Task A (%), Task B (%), Avg (%), Invariance error**.
Report mean +/- sample standard deviation on the SAME completed seed pairs;
state dataset, shared depth, matching location, calibration and cohort size.
Equivariant ZipIt denotes the fixed regular/full-fit variant unless explicitly
stated otherwise; keep mixed/equal/half variants in separate ablation tables.
Sources are original selected checkpoints; merged models use the declared
training-only BN reset. Invariance error retains the existing supported-task
probability-MSE definition, separately from hidden equivariance diagnostics.
Current specialists have only their own five-class head: an absent task scores
0% by label coverage, explicitly marked "head absent"; this is not a measured
cross-task representation-transfer score. Extending/refitting heads is a
separate supervised-readout experiment, never silently substituted for the
original source baselines. Existing raw scientific artifacts remain intact.

| Stage | Deliverable | State |
|---|---|---|
| 1A: native small CNN | Two same-task seeds; sources/ensemble/plain/field-aligned averages; persistent coefficients and correctness gates | Implemented; CPU smoke verified |
| 1A: source convergence | Ten quarter-width disjoint-digit sources, five independent pairs | Completed: recalibrated A 99.44 +/- 0.14%, B 96.32 +/- 0.40% |
| 1B: structured CNN compression | Official scalar, custom scalar, phase-blind and group-aware; 2/4/6 shared convolutions | Completed five pairs: depth 2/beta 1 group-aware 80.56 +/- 9.53%, scalar 84.80 +/- 3.26%; group-aware does not reliably beat scalar |
| 1B: reconstruction variants | Same Ward-style rule, regular or mixed output orbits; 2/4/6 shared convolutions | Completed five pairs: regular 83.19/62.25/45.91%, mixed 83.79/59.24/44.53%; equivariance preserved |
| 1C: independent data validation | Same C4 CNN on disjoint Fashion-MNIST classes, frozen rules and ten new initializations | Completed: depth-two scalar 64.92%, regular reconstruction 67.13%, mixed 69.15%; all 120 duplicate fixtures pass |
| 1D: noncommutative group | D4 Fashion-MNIST, matched scalar widths and current reconstruction rule | Completed 15 pairs: depth-two mixed 72.70%, official scalar 72.53%, scalar Ward 75.16%; symmetry retained |
| 1E: fitted equivariant maps | Same mixed output actions; raw-moment dense reconstruction; 15 pairs at depth two | Completed: full fit 83.59%, half 80.97%, equal means 72.70%; both improve all 15 pairs and retain symmetry |
| 2: C4 residual CNN | Author preactivation block adapted to separate-task MNIST/Fashion | Five pairs completed: output-matched regular full-fit block means 73.96 +/- 8.02% MNIST / 66.04 +/- 8.46% Fashion; scalar 62.44 +/- 9.10% / 52.43 +/- 11.09%; regular full fit higher on all ten pairs, symmetry retained |
| 3: residual CIFAR-10 study | Same six-block regular C4 architecture on RGB; scalar ZipIt with/without reconstruction fit | First pair depth comparison complete: regular full Avg 91.92/90.28/43.58%, scalar 89.93/87.08/58.67%, fitted scalar 92.13/90.98/69.34%; equivariance retained; second pair training launched |
| 4: Platonic Transformers | A useful shared nonlinear operator, then attention | Deferred; prior evidence retained |

## CIFAR-10 additional source cohorts

Current work: [anchored reconstruction validation](docs/reconstruction-fit-validation-plan.md).
Ridge x raw/symmetrized-moment ablations and held-out reconstruction reuse
19 existing ordinary-head C4 source pairs; ordinary pinned ZipIt ResNet-20
x4 is a separate portability phase. Frozen match decisions, explicit
fit/BN/diagnostic image roles, fixed default and source-relative reporting.
Existing-source stages are implemented/submitted, with no new specialist
training. Frozen manifest: `results/reconstruction_fit_launch_20261110T114431Z/study.json`.
Checks **29063888**, 19-pair runs **29063889**, summary **29063890**;
two A100s maximum. 657 candidate rows, plus separate source/Ward/Eq
references. Eight focused tests pass. Real MNIST CPU integration passes
all 33 conditions and reproduces cached default predictions at 2/4/6 blocks.
Migration preparation archives historical wrappers, inventories/removes
four obsolete venvs and verifies/compresses 387 old job logs. Scientific
artifacts and the active environment are retained. [Transfer instructions](docs/cluster-migration.md).
Base artifact packing **29064113**, final delta **29064114** after scientific
summary and base pack. Download `migration/20261110/` once `READY.json`
exists; source history, stable payload, ablation delta, manifests/checksums
and restore instructions are prepared. No ordinary ResNet training submitted.

Completed capacity study: widths ×1/×2/×4 with matched pairs 0/1, plus three
additional ×2 pairs (five total at that width). Ten new specialists, same
six blocks/ordinary heads and frozen merge settings. All six depths;
source-relative retention and actual FLOP curves; baseline and corrected
full-depth conditions reported separately. Existing results are reused.
[Protocol and expected outputs](docs/cifar10-width-study.md).
Launch manifest: `results/cifar10_width_launch_20261109T165619Z/study.json`.
Submitted chain: GPU check **29036484** → timing **29036486** → source
training **29036487** → trained merge gate **29036488** → comparisons
**29036489** → CPU tables/curves **29036490**. At most two A100s.
×4 CPU correctness gate and two focused/regression tests pass. Existing
120-row width curves are ready under the launch's `existing-summary/`.
All six stages subsequently completed with exit zero. Independent saved-
prediction verification reproduces all 270 rows exactly, all 252 aggregate
groups and 42 paired-difference groups; all 18 source hashes match.
Full-network baseline task-average accuracy at widths ×1/×2/×4:
equivariant 50.15/76.93/87.73%, fitted official scalar 69.15/81.79/88.33%.
The paired gap shrinks from −19.00 to −4.86 to −0.60 pp. At ×4, all six
depth means are within 0.60 pp of fitted scalar; full merging retains
91.56% of specialist accuracy at 48.43% fewer FLOPs than both sources.
Full-depth BN correction is secondary: ×4 equivariant 88.16%, fitted
scalar 88.18%. Five-pair ×2 replication has mean gaps below 0.40 pp through
five blocks; full baseline remains −4.62 pp. Width comparisons use two
matched pairs; no statistical equivalence or test result is established.
Six official-family ×4 rows have failed initial-partition diagnostics,
reported separately; all required structural controls pass. Final reports,
CSV, PDFs and PNGs: launch `summary/`; audit: launch `verification.json`.

Both source cohorts and their merge comparisons completed successfully.
All 120 metric rows were independently reproduced from saved predictions;
all eight source checkpoint hashes match. Verification:
`results/cifar10_source_variant_merges_launch_20261109T143347Z/verification.json`.
Wide equivariant task-average means at depths 1–6 are
93.89/93.35/90.80/89.53/83.92/76.93%, versus fitted official scalar
93.81/93.12/90.67/89.45/84.28/81.79%. Width improves deep equivariant
merging substantially; through five blocks its means are close to fitted
scalar, while full sharing still trails it. Full BN correction gives
77.61% equivariant versus 81.98% fitted scalar. Two pairs, validation only.
CLIP-target equivariant means are 91.34/90.43/87.05/84.17/74.05/61.67%;
full correction reaches 67.56%. This cohort does not establish an advantage
over ordinary targets: its source training and output readout differ, and
full sharing changes the joint scoring policy. Output-only embedding
averaging retains 91.92% task-average accuracy before hidden compression.
All equivariant invariance errors remain below 1e-12.
Prototype-aware export/readout is implemented:
partials retain two source embeddings; full models average transported
heads into one 512D embedding and score the shared bank. All six depths,
four methods and both full-depth normalization conditions are predeclared.
All 35 tests and the trained CLIP CPU gate pass required transport checks.
Official automatic mean/copy duplicate recovery fails on inactive CLIP
coordinates; its first lossy decision is traced and affected rows will be
marked, without altering the official algorithm or calling the diagnostic
passed. [Protocol](docs/cifar10-variant-merging.md).
Completed tag **20261109T143347Z**: training **29024355**, GPU gates
**29031894**, comparisons **29031895**, summaries **29031896**, all exit 0.
Maximum two total GPUs, complete checkpoints only.
Receipt: `results/cifar10_source_variant_merges_launch_20261109T143347Z/submission.json`.

On 2026-11-09 the user authorized two CIFAR pairs per new setting: current
width with fixed CLIP text targets, and width x2 with ordinary five-class
heads. Eight sources, A seeds 0/1 and B 10000/10001. Both keep six blocks,
the original 200-epoch SGD recipe, image pipeline and task/development split.
CLIP uses a shared normalized 10x512 ViT-B/32 text bank (pinned official
CLIP revision and verified weights), fixed cosine scale 100 and own-task
five-column CE. Backbone image weights remain randomly initialized.
Wide fields 12/24/48 give 348,449 trainable parameters; the narrow text
readout gives 100,214. CLIP source validation will score all ten prototypes,
including actual opposite-task accuracy. Its future merging requires the
prototype-aware readout adapter; the current five-logit adapter rejects it.
All 33 residual tests and both full-width CPU source gates pass. Submitted
tag **20261109T122554Z**, implementation **91ee5e0**: GPU checks **29024351**,
one-epoch timing **29024354** after both checks, eight-source training
**29024355** after timing succeeds. Maximum two A100s, 200 epochs/source,
four-hour source limits, invalid-dependency cancellation. Targets/configs/
reference-source/code hashes and the bank snapshot are in
`results/stage3/cifar10_source_variants_launch_20261109T122554Z/`.
Both new source roots are distinct from existing checkpoints. Full training
is scheduled; source accuracy and timing estimates are pending. Both GPU
checks completed 0:0 (CLIP 0:32, wide 0:29), with hidden relative RMS below
9.45e-7. Timing is queued; full sources wait for timing. Detailed protocol:
[CIFAR source variants](docs/cifar10-source-variants.md).

## Intermediate depths and capacity proposal

Authorized 2026-11-09: fill shared depths 3/4/5 on all twelve completed
matched source pairs and four methods. Load existing maps and shared-prefix
coefficients verbatim, retain source suffixes, use the same BN reset, and
reproduce two-block predictions as an anchor. No fitting, matching or
source training. Extend curves with 144 new rows, preserving the original
216 rows and both six-block normalization conditions. All 31 residual tests,
including the new full extension/summary integration, pass. Submission is
recorded below after verification.
Submitted tag **20261109T114902Z**, code **a437488**: GPU gates **29020346**
(indices 0,5,10), twelve-pair array **29020347** after all gates succeed,
CPU summaries **29020350** after all full jobs succeed. Maximum two A100s;
20-minute GPU / 5-minute CPU limits, invalid-dependency cancellation.
Receipt, old-map/backbone/source hashes and expected reports:
`results/matched_residual_depth_launch_20261109T114902Z/submission.json`.
Depth results pending. Capacity audit/proposal only; no new source training.

Capacity discussion: the current six residual blocks give conventional
main-path depth 14, not six layers. ZipIt's CIFAR model is nine blocks,
ResNet-20 x4, with 64/128/256 scalar channels versus our 24/48/96. First
proposed capacity ablation doubles fields to 12/24/48 at fixed six-block
depth, increasing native RGB trainable parameters 87,539→348,449. A
nine-block analogue at current width has 136,091 parameters. Width and depth
are separate axes; the paper's CLIP versus our CE heads are also a separate
setting difference. The original capacity proposal preceded the new source
cohorts submitted above. See
[capacity plan](docs/residual-capacity-plan.md).

## Matched fitted matchers across three datasets

Authorized 2026-11-09: compare unconstrained Ward + fitting, canonical-regular
equivariant Ward + fitting and official ZipIt + fitting, retaining plain
ZipIt as a reference. Reuse five MNIST, five Fashion and two CIFAR pairs;
no new source training. Shared depths 1/2/6, output matching, identical
calibration data, Ward loss and fitting Q/ridge/strength. Structured BN ties
regular orbits; scalar BN is independent, an explicit remaining architectural
difference. At full depth also apply the same BN1 full-affine transport and
downstream recalibration to all four methods. Both normalization conditions
are reported separately, without selecting one per method.

Each pair has 18 rows: two original sources and sixteen merge candidates.
Summaries require the frozen per-dataset cohort and report paired differences,
mean/sample SD, requested accuracy/FLOPs/invariance columns and the additional
unconstrained Ward row. Protocol:
[matched residual comparison](docs/matched-residual-comparison.md).
Submitted tag **20261109T105349Z**, implementation **d49ded2**: three-dataset
GPU gates **29016007** (indices 0,5,10), full twelve-pair array **29016008**
after all gates pass, CPU summaries **29016011** after all full jobs pass.
At most two A100s concurrently; invalid dependencies cancel. All 31 residual
tests pass, final new-test replay passes, and 198/198 scalar-Ward duplicate
fixtures pass on eleven existing full-calibration statistics sets. CIFAR
pair one is audited in its new job. Sources/configs/code hashes and commands:
`results/matched_residual_launch_20261109T105349Z/submission.json`.
Per-dataset mean/sample-SD reports will be under that directory's `summary/`.
Completed: all three gates, twelve full jobs and CPU summaries 0:0.
Full jobs took 3:08–3:26 each. All 216 prediction rows, 504 fitted maps,
1,008 automatic duplicate fixtures, 24 source hashes, 216 runtime booleans,
72 aggregate groups and 36 paired-difference groups independently verify.
The 48 corrected models retain 20,534,896 non-target state entries exactly.
No fresh forward pass, test evaluation or further submission in this audit.

Task-average accuracy means (%), primary normalization condition:

| Dataset | Shared blocks | Official ZipIt + fit | Unconstrained Ward + fit | Equivariant ZipIt |
|---|---:|---:|---:|---:|
| MNIST (5 pairs) | 1 | 75.23 | 74.67 | 73.96 |
| MNIST | 2 | 66.62 | 64.04 | 66.11 |
| MNIST | 6 | 39.75 | 39.04 | 35.72 |
| Fashion (5 pairs) | 1 | 57.59 | 59.84 | 66.04 |
| Fashion | 2 | 52.57 | 57.09 | 57.86 |
| Fashion | 6 | 35.07 | 36.47 | 39.50 |
| CIFAR (2 pairs) | 1 | 91.94 | 92.14 | 91.59 |
| CIFAR | 2 | 91.20 | 90.54 | 90.18 |
| CIFAR | 6 | 69.15 | 66.60 | 50.15 |

The matched controls explain much of the older MNIST advantage over plain
ZipIt through fitting. Partial equivariant means are close to fitted scalar
controls; this is descriptive comparability, not statistical equivalence.
Fashion retains higher equivariant means after matching fitting; compared
with unconstrained Ward, higher on 4/5 pairs at one/two blocks and 3/5 at
full sharing. Seed variability remains large. CIFAR partial gaps to Ward
fit are only 0.55/0.36 pp; full sharing remains substantially worse on both
pairs. All regular output invariance means stay about 1e-12.

The full-depth correction has no consistent cross-dataset benefit:
equivariant means become 35.89% MNIST, 37.84% Fashion, 55.81% CIFAR.
CIFAR still trails corrected official/Ward fits at 69.13/67.64%. Keep both
normalization conditions and all seed pairs; do not select conditions by
method or dataset. Detailed means/sample SD, paired differences, full
requested tables and verification:
`results/matched_residual_launch_20261109T105349Z/{report.md,verification.json,summary/}`.

## CIFAR-10: downstream calibration result

Completed 2026-11-08: gate **29000062**, full **29000063**, both 0:0
(0:38/0:48). Selective downstream recalibration makes the fixed BN1
correction useful on this first pair. All twelve conditions verify:

| Method | Recalibrated baseline Avg / Joint (%) | Diagonal + recalibration Avg / Joint (%) | Full affine + recalibration Avg / Joint (%) |
|---|---:|---:|---:|
| ZipIt | 58.77 / 36.94 | 57.88 / 36.01 | 57.88 / 36.01 |
| ZipIt + reconstruction fit | 69.23 / 46.01 | 70.74 / 46.03 | 70.78 / 46.37 |
| Regular equal mean (ablation) | 45.90 / 26.20 | 48.70 / 28.34 | 48.70 / 28.34 |
| Equivariant ZipIt | 43.56 / 25.74 | 52.70 / 32.54 | 53.02 / 33.92 |

Regular full-affine gains **9.46 percentage points Avg and 8.18 Joint**
over its identically recalibrated baseline; invariance **1.19e-12**.
Recalibration alone barely changes the original regular baseline
(43.58→43.56%), but changes the fixed full-affine correction from
37.16→53.02%. This supports the *combination* of coefficient transport
and downstream distribution adaptation; neither alone recovered performance.
It does not identify BN2 versus final BN as the cause, resolve the remaining
scalar gap, or establish seed generality. One pair, fully shared network,
5,000 validation images/four actions; test untouched.

All twelve saved-score rows independently reproduce metrics. Parent/source/
implementation hashes, maps, all affine targets, 5,440,772 frozen tensor
entries, 72 allowed statistics tensors, calibration counts, 108 component
rows, two copy-map equivalences and FLOPs verify. No new forward pass or
jobs during this check. Requested five-row tables and `verification.json`:
`results/stage3/residual_cifar10_c4/downstream_20261108T163125Z/seed_0/`.

## CIFAR-10: normalization transport intervention

Completed 2026-11-08: GPU gate **28997522** and full comparison **28997523**
both 0:0 (0:37/0:34). The intervention **does not recover accuracy** on this
first pair; every method's task mean worsens. Full validation/four C4 actions:

| Method | Baseline Avg / Joint (%) | Diagonal transport Avg / Joint (%) | Full transport Avg / Joint (%) |
|---|---:|---:|---:|
| Plain ZipIt | 58.67 / 36.91 | 44.22 / 26.12 | 44.22 / 26.12 |
| Fitted scalar ZipIt | 69.34 / 46.04 | 61.97 / 38.10 | 63.04 / 38.80 |
| Regular equal mean | 45.88 / 26.20 | 31.30 / 12.98 | 31.30 / 12.98 |
| Equivariant ZipIt (regular full) | 43.58 / 25.66 | 37.90 / 22.24 | 37.16 / 22.62 |

Regular invariance remains numerical (1.53e-12 baseline, 6.68e-13 diagonal,
6.27e-13 full). Baseline/diagonal cost is 178,650,768 FLOPs; full affine costs
180,143,760, with its explicit 1x1 operation counted.

The affine coefficients reach their prescribed targets and local feature
reconstruction improves strongly. For regular full, source-forced BN1 MSE
falls **2.053→0.280/0.273**, first-ReLU MSE **3.772→1.372/1.315**, and
block-output MSE **0.784→0.603/0.594**. Propagated block-output MSE also
improves **0.955→0.807/0.800**. This rejects the coefficient discrepancy as
a sufficient explanation or standalone accuracy fix: closer source features
under this metric do not automatically yield a better classifier. The
projection-based T=M D U surrogate is not an oracle for predictive quality.
Downstream BN2/final-BN statistics were deliberately frozen, so distribution
adaptation and nonlinear compatibility remain separate possibilities; neither
is established as the cause by this result.

Next controlled test authorized 2026-11-08: keep each saved correction fixed
and re-estimate only downstream block-six BN2/final-BN running statistics.
All twelve conditions include identically recalibrated baselines. Use the
same 4,096 training images/four C4 actions, sequential pooled FP64 moments
with modules in evaluation mode; final BN sees the updated BN2. This is an
explicit alternative statistics estimator, applied equally to every method,
not the earlier simultaneous training-mode BN reset. Gamma/beta, maps,
convolutions, heads and every upstream tensor remain exact. No gradients,
matching, head fitting or test evaluation. See the downstream-calibration
section of `docs/cifar10-residual.md` for checks and submission status.
Submitted: GPU gate **29000062**, full comparison **29000063** after gate
success; tag `20261108T163125Z`, implementation `e0258ea`. All 29 residual
tests pass, including the final integration replay. One A100 at a time,
20/30-minute limits. Receipt:
`results/stage3/cifar10_downstream_launch_20261108T163125Z/submission.json`.
Both completed; see the downstream-calibration result above.
All twelve prediction rows independently verify on 5,000 examples/four
actions, source hashes/maps match, four baselines reproduce, eight affine
targets and two copy-map equivalences pass. 5,405,948 frozen-state entries
and 108 component-error rows verify. No new inference in the independent
audit and no new jobs submitted during this check. Full tables/checkpoints/
diagnostics/`verification.json`:
`results/stage3/residual_cifar10_c4/normalization_20261108T140034Z/seed_0/`.

On 2026-11-08 the user authorized tackling the measured normalization mismatch.
Implemented `residual_merging normalization`, a controlled first-pair
intervention on **block 6 BN1 only** in the existing fully shared models.
All maps, convolutions, heads, other normalization coefficients and running
moments remain bitwise fixed. No BN reset, rematching, regression or gradients.

For each of plain scalar, fitted scalar, regular equal (ablation) and regular
full, compare three predeclared conditions: cached baseline; corrected
diagonal affine transport; full affine transport. For source evaluation BN
D x+b, target T=M D U, t=M b. Diagonal correction retains the actual cached
running mean/variance and sets gamma=diag(T)*sqrt(var+eps),
beta=t+diag(T)*mean. Full transport replaces that BN with a frozen 1x1 affine
operator T z+t. It has evaluation semantics, not training-mode BN semantics,
and its extra matrix multiplication is counted in FLOPs. No source nonlinear
suffix is retained in any condition.

For regular maps, T commutes with the assigned action and t is invariant;
their diagonal/bias obey the existing orbit tying. Roundoff-only group
projection is checked and recorded. ReLU and field representation stay fixed.
The target is an approximation based on source reconstruction x≈U z, not
a promise of source-function or predictive preservation. Downstream moments
are deliberately frozen for the first intervention; adaptation is separate.

Twelve candidate rows, full validation/four C4 actions, source rows reused
unchanged, requested five-row tables per normalization condition, and block-6
training-only feature reconstruction probes. Baselines must reproduce saved
predictions; non-target state must be exact; mean/copy diagonal and full
transport must agree numerically. Corrected models must meet their affine
targets and retain symmetry. Performance improvements are not pass criteria.
All 28 residual tests and the real-CIFAR tiny-model preflight pass. Details:
[normalization intervention](docs/cifar10-residual.md#normalization-intervention).
The actual trained full-width CPU gate also passes all twelve conditions and
eighteen controls, including cached baseline predictions, numerical agreement
of diagonal/full copy-map controls and exact non-target state. Each condition
has nine finite block-6 component diagnostic rows. Artifact:
`results/stage3/residual_cifar10_c4/cpu_norm_trained_check_20261108/`.
Its 32-image scores are execution checks, not benchmark findings.
Submitted 2026-11-08: trained GPU gate **28997522**, then full validation
comparison **28997523** on success. Tag `20261108T140034Z`, implementation
`ec9a657`; one A100 at a time for this chain, 20/30-minute limits and
invalid-dependency cancellation. Both accepted with the low-budget warning.
Receipt/config/code hashes and original checkpoint/map hashes:
`results/stage3/cifar10_normalization_launch_20261108T140034Z/submission.json`.
Full output:
`results/stage3/residual_cifar10_c4/normalization_20261108T140034Z/seed_0/`.
No idle monitoring; no additional source training or second-pair experiments.

## CIFAR-10: first two source pairs submitted

Frozen-map localization completed: GPU gate **28944907** and full run
**28944908** both 0:0 in 0:38/1:15. First-pair task means below retain source
suffixes (at six blocks only source final BN/ReLU/pool/heads remain):

| Shared blocks / readout | Scalar Avg (%) | Fitted scalar Avg (%) | Regular full Avg (%) | Regular full Joint (%) |
|---|---:|---:|---:|---:|
| 2 / source suffix | 87.08 | 90.98 | 90.28 | 74.84 |
| 3 / source suffix | 74.95 | 86.53 | 82.96 | 64.28 |
| 4 / source suffix | 71.64 | 84.65 | 80.42 | 61.12 |
| 5 / source suffix | 62.36 | 74.24 | 67.08 | 45.38 |
| 6 / source final BN/ReLU | 58.99 | 69.35 | 43.22 | 25.22 |
| 6 / shared final BN/ReLU (cached) | 58.67 | 69.34 | 43.58 | 25.66 |

The first >5 pp regular-mean drop is block 3 (-7.32 pp, first projection
and stage-2 map). Block 5 loses 13.34 pp; the largest loss is block 6
(-23.86 pp), an identity block. The final shared BN/ReLU switch changes mean
only +0.36 pp with an exactly identical backbone, so retaining separate final
normalization does not recover the collapse. Regular invariance remains
~1e-12. All four two-block anchors reproduce; all readout-control backbone
weights/running moments agree with the reference even before the exact copy.

Component diagnostics give a specific local suspect in block 6. With fresh
compressed source input (removing upstream propagation), first-BN normalized
source-reconstruction MSE is **2.053** for regular fit versus **0.427** for
fitted scalar; map-only errors at that BN output are **0.270/0.256**. After
the first ReLU, single-block errors are **3.772/0.883**. At block output,
regular single-block/propagated/map-only errors are **0.784/0.955/0.136**.
Thus map-only reconstructability and symmetry checks are insufficient to
predict the actual normalization/nonlinearity transfer. This is evidence of
a local mismatch to investigate, not a causal proof that BN alone causes
the accuracy loss. The block-3 step also changes a stage map, so it does not
isolate projection-shortcut causality.

Next suggested controlled test (not submitted): change only block 6 first-BN
transport, keeping maps/convolutions fixed; compare its current diagonal
normalization with the full transported equivariant affine operator and/or
training-only orbit-tied affine reconstruction. ReLU compatibility remains
a separate issue. Results, transitions and component reports are under
`results/stage3/residual_cifar10_c4/localize_20261106T141351Z/seed_0/`.
No new jobs submitted during this check; validation only, one pair.
Independent verification reproduces all twenty new prediction rows, keeps
six cached rows unchanged, checks both source hashes and bitwise-frozen maps,
and verifies all four two-block anchors, twenty transitions and 110 component
error rows. The paired readout-control prefixes match exactly across 1,622,640
stored tensor entries. See the run's `verification.json`; no new inference
was performed for this artifact verification.

On the user's baseline-comparison follow-up, clarify that the depth curve
already included plain official scalar ZipIt, but the original 55-site
component probes covered only fitted scalar and regular methods. The prior
0.427 first-BN error was fitted scalar, not plain ZipIt. Plain ZipIt's block-3
mean drop is 12.13 pp versus regular 7.32 pp, so that first projection/stage
step is a shared merging difficulty. At block 6 the plain drop is only
3.37 pp versus regular 23.86 pp: this is the additional regular-method failure.

The missing plain component control is now computed from its existing saved
six-block checkpoint on CPU, along with both fitted controls on the same
128 training images/four C4 actions, no fitting or BN reset. Block-6 single-
block BN1/ReLU/output errors are plain **0.438/0.601/0.472**, fitted scalar
**0.427/0.883/0.347**, regular **2.053/3.772/0.784**. BN1 map-only errors are
0.333/0.256/0.270 respectively. Both fitted CPU probes reproduce the earlier
GPU ratios (max absolute differences 1.18e-7/8.46e-7). This strengthens the
local normalization/activation-transport lead relative to plain ZipIt too;
a causal repair still needs an intervention. Common-device diagnostics and
verification: the localization run's `component_controls_cpu/` directory.
No GPU job or source training was submitted for this read-only checkpoint probe.

A further read-only BN coefficient audit clarifies why the generic dense-map
explanation alone was insufficient: fitted scalar is dense too. At evaluation,
source BN is D x+b; its encoded affine transport is (M D U) z+M b. For plain
mean/copy partitions M D U is diagonal, whereas fitted maps can induce mixing.
At block-6 BN1, relative off-diagonal Frobenius norms are plain/fitted-scalar/
regular-full **0/0.0476/0.1250**; actual calibrated-BN matrix errors relative
to that affine operator are **0.4819/0.4822/0.9161**. Regular-full diagonal
scale error is **0.9147**, so inaccurate diagonal scaling already accounts for
most of the coefficient discrepancy; missing off-diagonal terms alone are
not a complete explanation. Relative bias error is **1.1187**, versus scalar
0.5974/0.5305. These are unweighted coefficient norms, not causal task-loss
attribution. They motivate a transported-diagonal/bias correction as a control
before/alongside a full equivariant affine normalization. Both can respect
the existing regular action. No parameter changes/inference/training were
performed by this coefficient audit. Files:
`component_controls_cpu/bn_affine_audit.{json,md}` within the localization run.

The next authorized diagnostic locates the first large regular-merge loss.
Implemented `residual_merging localize`: use the first pair's exact nine saved
full-depth maps, compare prefixes through blocks 2/3/4/5/6, then isolate shared
final BN/ReLU against retained source final BN/ReLU. No matching or fitting
repeated. The two-block anchor must reproduce saved validation predictions;
the six-block readout comparison holds backbone weights/running moments
exactly fixed. At blocks 3/5, projection transport and a new frozen stage map
are introduced together, so the prefix curve does not isolate shortcut cause.
For fitted scalar/regular, compare propagated versus source-forced single-block
versus map-only source reconstruction around every block operation on 128
training images/four C4 actions. Candidate methods, labels, calibration and
BN reset remain fixed. Twenty new measured rows plus six cached source/full
rows; validation only. All 26 residual tests and a real-CIFAR tiny-source
preflight pass. Source recovery covers all 15 uncompressed/oracle prefix
fixtures, including both projection boundaries and the final normalization.
[Detailed construction and interpretation](docs/cifar10-residual.md#frozen-map-loss-localization).
Submitted after CPU verification: trained GPU gate **28944907**, then full
localization **28944908** after success, tag `20261106T141351Z`, implementation
`4d49e2f`. One A100 at a time for this chain, 20/30-minute limits and
invalid-dependency cancellation. Both accepted with the low-budget warning.
Receipt/source hashes/frozen-map hash/commands:
`results/stage3/cifar10_localize_launch_20261106T141351Z/submission.json`.
Full outputs:
`results/stage3/residual_cifar10_c4/localize_20261106T141351Z/seed_0/`.
Separate BN/ReLU probes give 55 component sites per fitted method, on 128
training images/four C4 actions. No idle monitoring or second-pair merge.

First-pair depth results (5,000-example development validation, four C4
actions; one pair, no SD): GPU gate **28944366** and comparison **28944367**
both completed 0:0, in 2:28/2:54. Source means remain 93.14% over their own
tasks. No head refitting or test evaluation was performed.

| Shared residual blocks | Scalar Avg / Joint (%) | Fitted scalar Avg / Joint (%) | Equivariant regular full Avg / Joint (%) | Eq invariance MSE | FLOPs (G) |
|---|---:|---:|---:|---:|---:|
| 1 | 89.93 / 72.38 | 92.13 / 76.49 | 91.92 / 76.66 | 3.88e-13 | 0.324 |
| 2 | 87.08 / 69.33 | 90.98 / 74.67 | 90.28 / 74.84 | 3.65e-13 | 0.303 |
| 6 (full) | 58.67 / 36.91 | 69.34 / 46.04 | 43.58 / 25.66 | 1.53e-12 | 0.179 |

At partial depths the equivariant task mean is 0.21/0.70 pp below fitted
scalar, with joint 0.17 pp higher at both, and symmetry retained. Full sharing
is substantially worse for the regular construction on this pair, including
against unfitted scalar; this is not evidence of full-depth comparability on
CIFAR. Equal-mean regular ablation scores Avg 89.20/84.04/45.88%, so the
full fit slightly worsens the fully shared equivariant candidate despite
improving local reconstruction. Source individual cost is 0.173G; savings
versus two sources are 6.56/12.71/48.46%, with equal candidate FLOPs per depth.

All fourteen saved prediction rows independently reproduce (5,000 examples,
four actions, 500 examples/class). Both original source hashes verify; all
fourteen scalar fits reproduce within floating-point tolerance, twenty-eight regular maps pass their
intertwiner/canonical-action audits, automatic duplicate fixtures pass and
branch maps remain fixed across depths. Full models contain no source tails
or runtime decoder. Uncompressed logits recover sources to 1.15e-5; structured
hidden RMS is at most 1.21e-6, full-head intertwiner error at most 4.77e-7.
Reports and independent `verification.json`:
`results/stage3/residual_cifar10_c4/merge_20261106T134015Z/seed_0/`.
No follow-up job submitted during this check. The second pair was still
training at inspection; its interim metrics are not final results.

First pair completed all 200 epochs: A0 job `28943800_0` took 21:38,
B10000 job `28943800_1` took 23:04. Selected minimum-validation-CE checkpoints
score 91.32%/94.96% own-task accuracy (mean 93.14%), with invariance MSE
2.72e-13/1.87e-13. GPU architecture checks and one-epoch timing both passed.

The user then authorized merging this completed pair at different depths.
Trained-model GPU gate **28944366**, followed by comparison **28944367**
after success, were submitted with tag `20261106T134015Z`. One pair only:
share stem plus one block, stem plus two blocks, or the full six-block
backbone. Compare original scalar ZipIt, scalar ZipIt + reconstruction fit,
regular equal means (ablation), and regular full fit (primary Equivariant
ZipIt). Source checkpoints, output matching, target widths, training-only
calibration and BN reset are fixed. No source/head training or test evaluation.
Gate/full limits are 20/30 minutes; one A100 at a time for this chain, with
invalid-dependency cancellation. Both accepted with the low-budget warning.
Receipt/source hashes/code hashes/commands:
`results/stage3/cifar10_merge_launch_20261106T134015Z/submission.json`.
Full output: `results/stage3/residual_cifar10_c4/merge_20261106T134015Z/seed_0/`.
No idle monitoring or automatic second-pair merging.

Training authorized 2026-11-06: GPU check **28943796**, one-epoch timing
**28943797** after the check, then source array **28943800**, indices 0–3,
after timing succeeds. These are two prescribed pairs: A0/B10000 and
A1/B10001, four specialists total, not the complete ten-source cohort.
At most two A100 jobs run concurrently; sources retain the frozen 200-epoch
recipe. Each source has a conservative two-hour wall limit, not a measured
duration estimate. Invalid dependencies cancel downstream jobs. No remaining
six-source training jobs submitted; the subsequent first-pair merge is above. Submissions were accepted
with the scheduler's existing low-budget warning. No idle monitoring.
Frozen config/code hashes, exact commands and output paths are recorded in
`results/stage3/cifar10_training_launch_20261106T130623Z/submission.json`.
Checks/timing outputs have tag `20261106T130623Z`; source outputs are under
`results/stage3/residual_cifar10_c4/sources/endpoints/eq/task_{a,b}/seed_{0,1}/`.

On 2026-11-06 the user authorized setting up CIFAR-10 and adding scalar
ZipIt with reconstruction fitting. Config `configs/cifar10/stage3_residual_c4.json`
keeps the six-block C4 residual architecture and regular widths 6/12/24,
with three trivial RGB input fields and a centred bilinear 32→33 resize.
FP64 interpolation followed by FP32 output avoids rotation-order coordinate
rounding; preprocessing quarter-turn commutation is checked. Grayscale
defaults/configs are retained. Task split is IDs 0–4/5–9; five prescribed
pairs have seeds `(r,10000+r)`. The official CIFAR archive is downloaded and
its published MD5 verified; development split is 45,000/5,000, independent
of the reserved 10,000-image test set.

Port the inspected pinned author CIFAR SGD recipe: 200 epochs, batch 128,
LR 0.1, momentum 0.9, weight decay 0.0005, LR multiplied by 0.2 every 60
completed epochs. Random crops/flips apply only during source training,
with our additional C4 augmentation. The smaller architecture, input resize,
mask and specialist tasks are explicit deviations, not a paper reproduction.
Prepared stages are data setup, check, one-epoch timing, two-source pilot,
remaining sources, merge check, five-pair merge, frozen-map test
evaluation and paired summaries. The subsequent first-two-pair submission
is recorded above; broader training/merging remains unsubmitted.

The standalone `residual_merging benchmark` compares output-matched one/two/
six-block sharing without a historical job-reference chain. Candidate methods
are original scalar ZipIt, **scalar ZipIt + reconstruction fit**, regular
equal means (ablation), and regular full fit (primary Equivariant ZipIt).
The scalar fit freezes the official clusters and uses the same group-averaged
raw moment, anchored regression, relative ridge and full strength as EqZipIt,
without intertwiner constraints. Its BN initialization stays the official
scalar map; ordinary scalar BN remains. Original scalar epsilon coefficients
are untouched. Both scalar methods have the same inference shapes/FLOPs.
The fitted scalar control separates fitting from unmodified ZipIt; matching
rule and equivariance constraints still differ from the regular candidate.

Default CIFAR comparison tables add **ZipIt + reconstruction fit** between
ZipIt and Equivariant ZipIt, retaining Model A/B and all requested metrics.
Equal-mean results are a separate ablation. Complete-cohort summaries require
all five pairs, compatible protocols/calibration, unique unchanged source
hashes, and report mean/sample SD. Source absent heads remain marked explicitly.
Test evaluation requires a completed validation reference and loads its saved
maps; it cannot refit maps from test activations. The same benchmark command
supports existing grayscale residual sources without retraining or overwriting
past results. [Protocol, formulas and prepared jobs](docs/cifar10-residual.md).
CPU verification passes: 25 residual tests, 27 planar tests (one CUDA-only
skip) and 13 task-study tests. Real CIFAR preflight checks the full default
source width, then trains two tiny-width sources for one epoch and exercises
all twelve candidate/depth constructions plus paired aggregation. These are
execution checks, not performance estimates. Default source hidden relative
RMS is 9.37e-7; tiny fitted/structured merges reach at most 1.84e-6 hidden
relative RMS and 1.91e-15 supported-head invariance MSE. Artifacts:
`results/stage3/residual_cifar10_c4/cpu_preflight_20261106/`.
The synthetic integration additionally verifies test-map reuse and refuses
test evaluation without a completed validation reference.

## Fully shared residual backbone completed

On the user's request, merge the entire architecture: one stem, all six blocks,
both projection shortcuts, final BN/ReLU and spatial pool. Only two linear
task readouts remain; no source backbone, nonlinear suffix or runtime decoder
is retained. Regular stage actions are exactly 6/12/24 original C4 fields.
Nine maps (three tied stage streams, six independent branch-hidden maps) use
the existing equal/half/full coefficient families. Projections act on the
shared preactivation with M_out W_skip U_in; each final head precomputes
H_source P_source U_source. Its trivial-output intertwiner is checked.

Reuse all ten trained pairs. Both matching locations, the same scalar/mixed/
regular methods, calibration, BN reset and validation protocol remain fixed.
First-stage maps/moments reproduce the completed two-block comparison.
All six hidden maps/moments stay fixed across locations. Earlier depths are
cached; fourteen full-depth rows are added per pair (60 curve rows total).

Twenty CPU tests and fourteen trained-MNIST integration constructions pass:
full uncompressed/oracle recovery through both projections, automatic scalar/
regular duplicate matching at nine interfaces, final head invariance, staged
equivariance and strict reload. Reusing hidden computations is checked against
independent recomputation, with exact moments/maps/actions/duplicate fixtures.
The real-width resource probe gives 391,294 expanded parameters versus 780,898
for both sources, 137.10M FLOPs versus 265.88M (-48.44%). This verifies shapes
and arithmetic counts, not predictive performance or latency.

Submitted 2026-11-06: GPU integration **28941339** (0,5), then full comparison
**28941340** (0–9) after both checks succeed; at most two A100s, twenty-minute
limits and invalid-dependency cancellation. Run tag `20261106T105402Z`,
implementation `2b1178e`. Receipt/source hashes and output paths:
`results/stage2/residual_full_launch_20261106T105402Z/submission.json`.
Full outputs: `residual_<dataset>_c4/merge-full_<tag>/seed_<r>/`.
Full jobs additionally validate the uncompressed network against entire
saved source validation logits. Both submissions accepted with the existing
low-budget warning. Both gates and all ten full jobs completed successfully
(full jobs 4:43–5:17). No source training or head refitting was performed.
Five-pair output-matched results, using regular full fit as the fixed primary
Equivariant ZipIt variant: MNIST Avg 35.72 +/- 6.37%, Joint 21.92 +/- 4.55%,
versus scalar ZipIt Avg 30.27 +/- 2.92%, Joint 17.28 +/- 1.61%. Fashion Avg
39.50 +/- 7.84%, Joint 23.89 +/- 6.43%, versus scalar Avg 27.96 +/- 7.62%,
Joint 14.35 +/- 4.25%. Primary invariance MSE means are 9.06e-13 / 6.53e-13,
versus scalar 1.81e-1 / 1.83e-1. Regular full fit is higher on four MNIST and
all five Fashion pairs; mixed full fit scores Avg 39.15% / 35.46% and remains
a separately reported ablation.
Full-sharing performance remains much lower than partial sharing. The regular
output-matched Avg/Joint depth curve is MNIST 73.96/57.04% (one block),
66.11/47.88% (two), 35.72/21.92% (six); Fashion 66.04/46.71%, 57.86/40.21%,
39.50/23.89%. Structure/equivariance checks pass despite the predictive loss.
All 140 new prediction rows, twenty specialist table rows, ten full-validation
uncompressed controls, twenty checkpoint hashes and 540 regular interface
maps independently verify; all 460 cached curve rows are unchanged. Maximum
structured hidden relative RMS 3.21e-6, output invariance MSE 3.36e-12;
full uncompressed validation max logit difference 3.32e-5. Checkpoints contain
one six-block backbone and two linear heads, with no source suffixes or
runtime decoders. Regular candidates have 391,294 expanded parameters and
137,096,880 FLOPs (-48.44% versus both sources); source individual cost is
132,941,088 FLOPs. No latency claim. Verification reuses saved predictions.
The completed four-row source/merge tables, ablations and depth curves are in
`results/stage2/residual_full_launch_20261106T105402Z/report.md`, with
`summary.json` (all 600 curve rows and table statistics) and `verification.json`.
Original specialist rows have unsupported heads marked explicitly; source
FLOPs derive from identical source architectures and verified paired counts.
Five pairs per dataset, validation only. No new jobs submitted in this check.
[Full architecture and readout transport](docs/residual-first-merge.md#full-backbone-merge-all-six-blocks-and-final-normalization).

## Complete-first-stage depth comparison completed

Add shared stem plus BOTH first-stage identity blocks (five shared convolutions),
reusing the five trained pairs on each dataset and cached zero/one-block results.
The same stream map is tied through both sums, with one hidden map per branch.
Regular variants retain six canonical C4 fields at all three interfaces, with
the existing dense circulant coefficient family. Four native blocks and each
task head remain per suffix, starting at the first width-changing projection.
No source training, width change or merging hyperparameter search introduced.

Compare scalar and mixed/regular equal/half/full at input/output matching;
the new output site is the BN/ReLU after the second residual sum. Both hidden
maps/statistics stay fixed across locations. Original input interfaces must
reproduce earlier maps/moments; scalar/source controls reproduce predictions.
Evaluate task-aware and joint accuracy, symmetry, seed variability and FLOPs.

Seventeen CPU tests and the trained-MNIST integration pass, including two-block
uncompressed/duplicate recovery, projection-boundary decoding, symmetry, strict
reload and explicit skip/decoder FLOPs. GPU integration **28939294** (indices
0,5) gates full comparison **28939295** (indices 0–9), at most two A100s,
twenty-minute limits and invalid-dependency cancellation. Submitted 2026-11-06,
tag `20261106T093708Z`; implementation `82daea7`. Receipt and frozen source hashes:
`results/stage2/residual_depth_launch_20261106T093708Z/submission.json`.
Outputs: `residual_<dataset>_c4/merge-depth_<tag>/seed_<r>/`, 46 full depth-curve
rows per pair, including cached earlier depths. Both submissions accepted with
the existing low-budget warning. All ten comparisons completed successfully
(2:12–2:26 each). Output matching at two shared blocks, five-pair task means:

| Method | MNIST | Fashion-MNIST |
|---|---:|---:|
| Scalar matcher + adapter | 47.93 +/- 7.84% | 47.77 +/- 15.55% |
| Mixed full fit | 63.67 +/- 4.84% | 55.26 +/- 17.08% |
| Regular equal mean | 52.12 +/- 4.48% | 46.87 +/- 14.45% |
| Regular half fit | 60.87 +/- 4.54% | 54.69 +/- 14.01% |
| Regular full fit | 66.11 +/- 6.92% | 57.86 +/- 12.38% |

Regular full fit exceeds scalar task mean on all ten pairs. Joint means are
47.88% MNIST / 40.21% Fashion, versus scalar 31.65% / 30.78%. Against one
output-matched block, regular full-fit task means decrease 7.86/8.18 pp;
the tied stream map is rematched at each output boundary. Input-matched
two-block means are also lower (37.74/40.99%) while the original input maps
are held exactly fixed. This establishes a depth/performance tradeoff in
these constructions without isolating the dominant source of compression loss.
FLOPs are 233.87M/image, -12.04% versus the unmerged pair (-5.85% at one block),
including both skips and decoders; no latency measured. Four native blocks
and each task head remain per suffix.
All 180 new prediction rows, twenty source hashes and 180 regular interface
maps verify; all 320 cached rows remain unchanged. Both hidden maps/moments
are fixed across sites; old input interfaces and source predictions reproduce.
Regular hidden relative RMS <=1.56e-6, output invariance MSE <=5.72e-12;
six canonical regular fields at all three interfaces. Reports, grouped
summary and verification are beside the submission receipt. Validation only,
five pairs; verification reuses saved predictions without fresh forward inference.
No new jobs submitted. Shared projections remain a later extension.
[Depth protocol](docs/residual-first-merge.md#next-depth-the-complete-first-stage).

## Five-pair residual replication completed

On the user's request, extend the frozen residual comparison to five prescribed
pairs on BOTH MNIST and Fashion-MNIST: A initialization r and B initialization
10000+r, r=0..4. Reuse completed pair 0 sources/results; train only the sixteen
missing specialists for pairs 1–4, with the original 31-epoch configs. Compare
scalar, mixed equal/half/full and regular equal/half/full at both input/output
matching sites and both stem/stem-plus-first-block sharing boundaries. Regular
outputs keep six canonical C4 fields at both interfaces; dense coefficients,
calibration, BN reset and all correctness gates remain unchanged.

Fifteen CPU tests pass, including nonzero-pair selection and rejection of an
incorrect initialization seed. Both source protocols pass compatibility checks
without retraining pair 0. Submitted arrays: GPU integration **28927320**,
sixteen-source training **28927321** after integration success, then eight-pair
comparison **28927322** after all new training succeeds. At most two A100s
per active stage, twenty-minute limits, invalid-dependency cancellation.
Run tag `20261105T165418Z`; receipt and all ten result paths:
`results/stage2/residual_pairs_launch_20261105T165418Z/submission.json`.
New pair outputs: `residual_<dataset>_c4/merge-pairs_<tag>/seed_<r>/`.
All arrays completed with exit code zero: sixteen new specialists (4:30–5:02
each), eight new pair comparisons (3:57–4:13 each), plus both GPU gates.
Output-matched stem plus block 1, task mean +/- sample standard deviation:

| Method | MNIST | Fashion-MNIST |
|---|---:|---:|
| Scalar matcher + adapter | 62.44 +/- 9.10% | 52.43 +/- 11.09% |
| Mixed full fit | 68.35 +/- 10.78% | 66.28 +/- 6.80% |
| Regular equal mean | 64.92 +/- 5.83% | 61.20 +/- 12.82% |
| Regular half fit | 70.69 +/- 4.49% | 64.22 +/- 11.53% |
| Regular full fit | 73.96 +/- 8.02% | 66.04 +/- 8.46% |

Regular full fit exceeds scalar on all ten pairs, including all eight new pairs.
Against mixed full fit, its mean improves on MNIST and is essentially equal
on Fashion. Joint means are 57.04% / 46.71%, versus scalar 43.86% / 35.79%.
Input-matched stem-only regular full fit retains 96.36 +/- 0.69% MNIST /
91.24 +/- 1.61% Fashion; raw unmerged pairs score 97.70 +/- 0.21% /
94.67 +/- 0.19%. Input-matched block means remain weaker (49.53/56.38%).
All 320 saved prediction rows, twenty source hashes and 120 regular interface
maps independently verify. Regular hidden error <=9.18e-7, output invariance
MSE <=5.05e-12; six canonical regular fields at both interfaces. Cached
statistics are bitwise identical and scalar/source predictions reproduce.
Full reports, summary and verification are beside the submission receipt;
verification reuses saved predictions without fresh forward inference.
Five pairs, validation only; pair 0 motivated the focal rule. No new jobs
submitted, untied maps or deeper sharing introduced.

## Regular representation preserved; dense-map comparison completed

The user's preferred next construction preserves exactly the representation
of one original specialist: six regular C4 fields (24 channels), from twelve
concatenated regular fields. Enforce this at BOTH stream and branch-hidden
interfaces, explicitly canonicalizing group coordinates and checking every
group action. Smaller mixed output orbits are retained only as an ablation.
The half/full fits keep the relaxed coefficient family from the meeting notes:
M and U have general real right-group-convolution blocks, not just one
selected phase or a scalar identity. Check identity-row weight sharing as
well as full intertwiners and rank. Source normalization sets remain regular.

Compare both previously tested matching locations against their cached mixed
results, with bitwise identical cached source statistics, widths, source
checkpoints and calibration budgets. Rematch both interfaces under regular
output constraints, then apply the same half/full fitting. No new source
training, seeds or hyperparameter changes. Scalar/source controls must
reproduce their saved predictions; convolution/matrix-product FLOPs stay fixed.
Fourteen tests and the trained-MNIST CPU integration gate pass at both sites;
all regular maps have six four-coordinate orbits and fitted M has multiple
phase coefficients in all 72 field-pair blocks. GPU integration array 28925978 gates full array 28925980, indices 0–1
for MNIST/Fashion, tag `20261105T155155Z`. Receipt:
`results/stage2/residual_regular_launch_20261105T155155Z/submission.json`.
Both arrays completed successfully. Scalar/source predictions reproduce the
cached controls; statistics are bitwise identical. Input-matched regular
full-fit stem means are 96.52% MNIST / 91.36% Fashion, versus mixed
96.36% / 91.64%. With output matching and the first block shared, regular
equal/half/full score 63.60/70.14/72.82% MNIST and 64.48/67.68/74.36% Fashion.
Corresponding scalar scores are 64.24% / 67.74%; mixed full fit scores
53.32% / 68.76%. This supports keeping regular representations with dense
coefficients, but is not a uniform improvement: input-matched Fashion half
fit falls from mixed 75.94% to regular 67.98%, while full fit rises from
71.22% to 74.56%. All 64 saved prediction rows independently verify (40 new,
24 cached); regular hidden error <=6.52e-7, output invariance MSE <=2.88e-12.
One source pair per dataset, validation only; no replicated selection claim.
Verification receipt is beside the submission receipt. No new jobs submitted.
[Representation-preserving protocol](docs/residual-first-merge.md#preserve-regular-representations-while-relaxing-the-coefficients-of-m).

## Residual stream-location comparison completed

The full pinned official ResNet-20 graph engine agrees with our convolution/BN
transport assembly across three stages and twelve map sites, including
projection and identity shortcuts, with corresponding, unequal/within-source
and actual greedy maps. The only initial discrepancy was integer BN batch
counters; align their averaging. BN reset removes their predictive effect.
This audits the author's postactivation ResNet, not a claim of architectural
identity with our preactivation model or reproduction of paper accuracy.

The controlled follow-up reproduces the original input-matching controls and
compares stream matching at the next BN/ReLU after the first residual sum.
All branch-hidden maps/coefficients remain frozen from the first experiment;
their natural-source statistics must be bitwise identical. Stream maps remain
tied; all other settings and source checkpoints are fixed. Input controls
must reproduce saved full predictions/accuracies. Twelve tests and the
trained-MNIST CPU integration gate pass. GPU integration array 28924135 gates
full array 28924137, both indices 0–1 for MNIST/Fashion. Tag
`20261105T145341Z`; receipt in
`results/stage2/residual_location_launch_20261105T145341Z/`. Both accepted
with the existing low-budget warning; both now completed successfully.
Input controls reproduce previous accuracies/logits, and hidden maps/statistics
remain bitwise fixed. First-block scalar improves 47.21->64.24% MNIST and
61.61->67.74% Fashion. Equal/half/full move 57.18->43.78 / 51.64->49.24 /
45.56->53.32% on MNIST and 70.68->60.38 / 75.94->69.90 / 71.22->68.76%
on Fashion. Every stem-only condition worsens. Moving one tied map's matching
site is not a general fix. Structured symmetry remains numerical, resources
are unchanged at each boundary, and every recovery/reload gate passes.
The full graph audit (including counters) has max logit error 4.77e-7.
All forty saved prediction rows, original controls and fixed hidden maps
independently verify; receipt saved beside the submission receipt.
Next proposed diagnostic: combine the original input map with the new output
map and transport the skip M_out U_in, keeping branch maps fixed. Not submitted.
Both datasets use the same rule;
no untied stream maps, retraining or extra seeds are introduced. Full design:
[first residual merge](docs/residual-first-merge.md#official-graph-audit-and-controlled-matching-location-test).

## First residual merge completed — 2026-11-05

Implemented the residual-specific tensor adapter for a shared stem and a shared
stem plus one complete identity block. Both original task heads and five later
blocks remain; source prefix parameters are physically removed. The same
stream map is tied through the residual sum, the actual shortcut M U is kept,
and boundary decoding happens before the retained suffix's first BN/ReLU.
Compare the pinned official scalar matcher, mixed Ward equal means, and the
existing half/full anchored fits. Add raw and BN-reset unmerged references.
The source recipe and checkpoint selection remain unchanged.

Ten CPU source/merge tests pass, including pinned-handler parity and exact
FLOP accounting for explicit skip/decoder maps. The trained MNIST CPU
integration gate passes native export, uncompressed, oracle duplicates,
all four automatic official duplicate activation fixtures, symmetry and strict
reload across all eight compressed constructions. Its 32-example accuracies
are execution checks only. Full comparisons use 1,024 calibration images,
4,096 BN-reset images and the full 5,000-example validation union. Protocol,
equations, scope and resource-count conventions:
[first residual merge](docs/residual-first-merge.md). Deeper residual compression
and five-pair replication are not submitted. GPU integration checks 28921323
gate full comparison array 28921324, both indices 0–1 for MNIST/Fashion.
Output tag `20261105T130402Z`; receipt under
`results/stage2/residual_merge_launch_20261105T130402Z/`. Both arrays completed.
Stem mean accuracy (scalar/equal/half/full): MNIST 93.24/92.24/96.16/96.36%,
Fashion 84.83/89.68/91.12/91.64%. Adding block 1 gives
47.21/57.18/51.64/45.56% MNIST and 61.61/70.68/75.94/71.22% Fashion.
All recovery controls pass. Structured hidden error <=6.28e-7 and output
invariance MSE <=2.50e-12; scalar breaks output invariance. Arithmetic changes
are +0.35% for stem-only and -5.85% for the shared block, including explicit
decoders/skip. One pair per dataset; no seed replication or test evaluation.
Next proposed diagnostic: separate the residual-output map from the input
map, using the already explicit transported skip M_out U_in. This relaxes
an algorithmic tie while preserving equivariance; no new job submitted.
All twenty prediction rows independently verify against stored metrics and
source hashes; verification receipt is saved beside the submission receipt.

## Residual source pilot completed — 2026-11-05

All four tasks in training array 28920274 completed 31 epochs (exit zero).
Selected-checkpoint own-task validation accuracies are MNIST A/B
99.60/96.32% (mean **97.96%**) and Fashion A/B 92.60/97.00%
(mean **94.80%**). Each is selected by validation cross entropy over all C4
actions; Fashion A's final-epoch 92.76% is not the selected checkpoint.
Runs took 4:36–4:46 each. Output probability-invariance MSE is at most
1.04e-12. Accuracy flattens but some losses still improve; this is a useful
pilot, not proof of complete convergence. No jobs remain queued or running.

The pilot established sources for the first residual-graph merge described
above. Scalar ZipIt and equivariant equal/half/full maps are compared at the
stem and first identity block. Five-pair replication remains unsubmitted. Full numbers and source receipts:
[residual results](docs/residual-mnist-setup.md#pilot-results--completed).

Submission history:

After preparing the setup without submission, the user authorized launching
training. GPU checks 28920043 gate timing 28920045; CPU release 28920047 then
queues only task A seed 0 and task B seed 10000 on each dataset (four sources),
with at most two training GPUs. The wall limit is 35% above the slowest
31-epoch estimate plus ten minutes, with a twenty-minute minimum. A release
guard stops estimates requiring more than twelve hours. Five-pair replication
remains unsubmitted. Slurm accepted all three jobs with a low-budget warning.
Receipts and the release script: `results/stage2/residual_launch_20261105T115826Z/`.

The C4 residual specialists use the same two datasets. Six author-style preactivation blocks
have widths 6/12/24 regular fields (24/48/96 scalars), four identity skips and
two preactivated 1x1 projection skips. One-channel 29x29 inputs reuse existing
padding/mask and the same disjoint tasks, split and seed offset. Source Adam
recipe is unchanged: 31 epochs, lr 5e-5, wd 1e-5, batch 64. A one-pair pilot
and timing precede five-pair replication. Group/spatial mean pooling and a
five-class head make the readout invariant. Source size: 87,287 parameters.

Both full-width CPU checks pass all captured interfaces, synthetic backward,
strict native reload and train/eval cache transitions; maximum hidden relative
RMS 1.28e-6, logits 8.95e-8. Four dedicated residual tests also pass. At submission, GPU timing and source
training are pending; no residual merging has been run.
The deeper residual compact merger remains future work: stage-tied
stream maps, independent branch-hidden maps, correctly transported projection
shortcuts and a true identity only where M_out U_in=I. The serial-CNN merger is
not reused as if the residual graph were serial. Choices, adaptations and
prepared job stages: [residual setup](docs/residual-mnist-setup.md).

## Frozen fitted-map transfer complete — 2026-11-05

All C4 MNIST/Fashion and spherical comparisons and summaries completed.
The final Fashion pair/summary jobs were 28918919/28918922. No jobs remain
for this study. Sources were reused; ridge 1e-4 and strengths .5/1 stayed
fixed, with no gradient training, validation tuning or test evaluation.

| Planar benchmark (two shared convolutions) | Pairs | Scalar ZipIt | Equal means | Half fit | Full fit |
|---|---:|---:|---:|---:|---:|
| C4 MNIST | 5 | 84.80% | 83.79% | 91.18% | 92.09% |
| C4 Fashion-MNIST | 5 | 64.92% | 69.15% | 80.74% | 82.88% |
| D4 Fashion-MNIST (prior reference) | 15 | 72.53% | 72.70% | 80.97% | 83.59% |

Both fits improve every seed pair and each individual task in all three
planar settings, with the same output representations, widths and parameter
counts. Full-minus-equal paired gains are +8.30 pp [5.83, 10.77] on C4 MNIST,
+13.73 [6.43, 21.02] on C4 Fashion, +10.89 [7.39, 14.40] on D4 Fashion.
Intervals concern seed variability conditional on the fixed data splits.
Equivariance remains at numerical precision. The objective is useful accuracy
comparable to ZipIt with equivariance retained; superiority is not required.

Spherical SO(3) whole-field mixing is a separate architecture test with two
cross-task pairs. At depth one equal/half/full means are 97.68/97.10/96.69%;
at depth two 94.46/95.40/93.81%. Half's depth-two deltas are -0.21/+2.10 pp;
full lowers both pairs. Useful baseline-like accuracy remains, but a consistent
fitting advantage is not established there. All native field-map commutation,
transport and reload controls pass. This narrower whole-field family does
not compress orientation coordinates.

All 50 C4 comparison prediction rows and 36 spherical before/after rows were
independently verified, supplementing the 90-row D4 verification. Calibration
preflight also confirmed the shared helper reproduces the original fit.
Legacy-reader and float32 action-rounding failures and retries are preserved;
fixes did not change fitted coefficients. Full protocol, standard deviations,
per-task/joint tables and artifacts:
[transfer results](docs/fitted-map-transfer.md). No new jobs launched in this
check; the subsequent residual pilot submission is recorded above. Transformer
experiments remain deferred.

## Fitted equivariant maps complete — 2026-11-05

All corrected jobs completed: gate 28893678, pairs 1–14 under 28893681,
summary 28893683. At two shared convolutions across all fifteen D4 pairs,
equal-average mixed maps give 72.70 +/- 7.01% task mean, half-fit
80.97 +/- 3.72%, full-fit 83.59 +/- 3.02%. Full improves all fifteen pairs
by a mean +10.89 pp (paired 95% CI [7.39, 14.40]); half improves all fifteen
by +8.28 [5.85, 10.71]. Both individual tasks improve on every pair.
Original scalar ZipIt gives 72.53%, scalar Ward 75.16%, and unmerged sources
93.06%. The target remains comparable ZipIt accuracy with equivariance
preserved; superiority is not required for success.

Output actions, scalar widths, checkpoints, calibration and BN affine
initialization are fixed. Dense fits use raw training moments; no gradient
training. Output invariance MSE stays below 3.51e-12 and hidden relative
RMS below 4.38e-7. All 45 shared/control models pass strict reload. All 90
comparison rows were verified independently from saved predictions; the
fifteen equal-average controls reproduce previous task/joint accuracies
exactly. Parameter counts match within each pair; no new timing was run.
The original failed gate and cancelled dependent submissions are preserved;
only bookkeeping changed for the successful retry, not numerical fitting.

This is positive evidence that fitting more general equivariant maps recovers
useful information beyond the hard averaging/copying family while retaining
the same mixed representations. It is currently established at this depth
on this dataset/group. [Full findings and protocol](docs/fitted-equivariant-maps.md).
Outputs: `results/stage1/fashion_d4/fitted_maps/summary/`.
No new jobs were launched during this results check.

## Structural guarantee audited — 2026-11-04

All 540 saved maps (15 D4 pairs, six interfaces, six methods) were audited
without training/inference. Every structured map passes full-group closure,
the exact induced group law and both intertwining identities. Regular maps
also satisfy the meeting notes' weight-sharing formula after canonical orbit
reordering. Mixed's 90 maps have smaller output orbits but each complete fiber
action is faithful to D4; residuals are at most 1.12e-16. This guarantees
equivariance under their induced representations, not equivalence to source
regular representations or lossless reconstruction. The appendix proof now
states the group law and coset interpretation explicitly. Mathematical versus
algorithmic restrictions and full audit results are in
[the method explanation](docs/orbit-merging-explained.md#10-structural-audit-after-the-meeting--2026-11-04).
Artifacts: `results/stage1/fashion_d4/structural_audit/`. The objective remains
performance comparable to ZipIt with equivariance retained.

## D4 confirmation complete — 15 independent pairs

The scalar Ward control and twenty new source trainings are complete, with
all 15 pair comparisons aggregated into 600 validation rows. The final CPU
job 28868520 was stuck on a down partition; the same summary command was
completed directly and the redundant queued job cancelled. All source hashes,
recipes, calibration identities and per-condition coverage passed validation.

At 2/4/6 shared convolutions, official scalar ZipIt task means are
72.53/49.60/39.78%, scalar Ward 75.16/52.37/39.65%, regular Ward
66.25/43.55/34.23%, and mixed Ward 72.70/50.58/38.93%.
The primary depth-two mixed-minus-official difference is +0.17 points,
95% paired interval [-4.86, +5.20], with 10/15 wins. On the new ten pairs
alone it is -1.51 [-8.96, +5.95]: the initial mean advantage did not replicate.
This does not establish equivalence. Mixed-minus-scalar-Ward is -2.46
[-5.99, +1.06] overall. Scalar Ward's higher shallow mean shows that the
reconstruction objective is useful without the group constraints too.

Mixed retains invariance MSE below 2.40e-12 and improves over regular Ward
by 6.45 shallow accuracy points. Official/scalar-Ward automatic duplicate
recovery passes 360/360 and 180/180 fixtures; all 135 Ward/control models
pass strict reload and physically share their prefixes. Results are validation
only; no new runtime jobs were run. Full findings and fixed protocol:
[confirmation study](docs/d4-confirmation.md). Tables and verification receipt:
`results/stage1/fashion_d4/summary_15pairs/`.

## Initial five-pair D4 validation

All D4 jobs completed: smoke 28862912, ten sources 28862918, five comparisons
28862920, summary 28862922 and GPU cost 28862924. Five-pair task means at
2/4/6 shared convolutions are scalar 69.81/47.02/41.72%, regular reconstruction
64.16/42.54/36.84%, mixed reconstruction 73.33/49.92/40.70%. Unmerged sources
average 93.22%. Mixed exceeds scalar by +3.51 points at depth two (4/5 wins)
and +2.91 at depth four (3/5), with -1.02 at full sharing. Mixed exceeds the
same-objective regular-only control by 9.17 points at depth two (4/5 wins).
This supports relaxing the regular-field output restriction for D4, without
establishing universal superiority. All 120 trained-source duplicate fixtures
pass. Reconstruction invariance MSE is below 3.63e-12 and hidden relative RMS
below 1.02e-6. Fifty main result rows were verified from saved predictions;
both 330-row C4/D4 runtime tables passed consistency checks.

D4 latency at batch 64 for both heads: native sources 5.224 ms, equivalent
exported sources 2.199 ms, depth-two scalar 1.882 ms, regular 2.673 ms, mixed
2.870 ms. The mixed merge is slower than the exported pair despite 14.94%
fewer convolution FLOPs. Export accounts for much of the native-relative
speedup. Optimization/profiling is needed to obtain a practical shallow-merge
speed benefit beyond export. No new jobs are launched in this results check.

Full findings: [D4 protocol/results](docs/fashion-d4.md). Method and proof:
[meeting explanation](docs/orbit-merging-explained.md). Artifacts are under
`results/stage1/fashion_d4/summary/` and `inference_cost/gpu_28862924/`.
Results remain validation-only; runtime measures eager resident-input FP32
inference on an A100, not a compiled deployment.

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

GPU timing jobs 28854845 (C4) and 28862924 (D4) completed across five pairs,
joint/known-task inference and batch sizes 1/64, with three 50-forward rounds.
For C4 both-head batch 64, native/exported sources take 5.201/2.194 ms,
depth-two scalar 1.877 ms, regular reconstruction 2.662 ms and mixed 2.966 ms.
The exported reference is necessary to separate implementation effects from
sharing. Full-depth regular reconstruction is faster than exported sources;
shallow reconstruction and the mixed implementation do not show that benefit.
Known-task FLOPs remain equal to one specialist. Results:
`results/stage1/fashion_c4/inference_cost/gpu_28854845/report.md` and the
corresponding D4 report linked above.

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


## Completed residual follow-ups — 2026-11-21

C4 ×4 five-pair replication, fixed-source target-width runs, and the paired
unfitted ablation are complete; consolidated protocols, figures and verified
results are in [the capacity study](docs/cifar10-width-study.md). The ordinary
ResNet portability control is in [matched comparisons](docs/matched-residual-comparison.md).

Both D4 studies completed successfully: five fresh pairs, five methods and
full-backbone sharing in each setting. CIFAR-10 joint validation accuracy
(mean ± sample SD):

| D4 source setting | Native parameters | Original ZipIt | ZipIt + fit | Scalar Ward + fit | Equivariant unfitted | Equivariant + fit |
|---|---:|---:|---:|---:|---:|---:|
| Same scalar widths as C4 ×4 | 695,201 | 53.60 ± 4.13 | 65.42 ± 3.22 | 64.09 ± 2.75 | 47.06 ± 1.56 | 58.97 ± 5.39 |
| Approximately matched C4 ×4 parameters | 1,394,226 | 60.29 ± 3.92 | 70.44 ± 2.60 | 69.89 ± 2.83 | 51.38 ± 4.67 | 64.98 ± 3.15 |

The wider D4 sources are within +0.275% of C4's 1,390,397 parameters.
Equivariant merging loss relative to unmerged sources falls 22.512→17.072 pp,
but fitted scalar ZipIt still leads by 5.4595 pp joint, in every pair. Fitted
hidden error is at most 1.33e-6 and output invariance MSE at most 7.61e-13
across both studies. Strict transport/reload gates pass; scalar duplicate
partition diagnostic failures remain reported. Merged cost rises 2.811→5.633
GFLOPs. All results are validation-only; test data remains unused.

Protocols, job IDs, independent verification receipts and artifact locations:
[D4 confirmations](docs/d4-residual-confirmation.md). All corresponding jobs
completed. No performance parity or general group-size scaling law is claimed.

# First C4 residual merge experiment

The first experiment reuses the completed specialist pair on each of MNIST
and Fashion-MNIST: task A classes 0–4, seed 0; task B classes 5–9, seed 10000.
The objective remains accuracy comparable to scalar ZipIt with equivariance
retained. No extra source training, head fitting or gradient optimization.
Only development validation is evaluated. This is one pair per dataset.

## Results — both datasets completed

GPU integration array 28921323 and full comparison array 28921324 completed
successfully. Both full runs evaluated 5,000 validation examples under four
C4 actions, using the frozen calibration and BN-reset budgets. These are one
independent source pair per dataset, not seed-averaged estimates. All twenty
saved prediction rows were independently checked for example/class counts,
per-task and joint accuracy, and invariance; source hashes also match. Receipt:
`results/stage2/residual_merge_launch_20261105T130402Z/verification.json`.
This verification reuses saved predictions rather than repeating forward inference.

| Method | MNIST stem | MNIST stem + block 1 | Fashion stem | Fashion stem + block 1 |
|---|---:|---:|---:|---:|
| Scalar ZipIt matcher + adapter | 93.24% | 47.21% | 84.83% | 61.61% |
| Equivariant equal means | 92.24% | 57.18% | 89.68% | 70.68% |
| Equivariant half fit | 96.16% | 51.64% | 91.12% | 75.94% |
| Equivariant full fit | 96.36% | 45.56% | 91.64% | 71.22% |

Entries are task-aware mean accuracy. The original unmerged pairs score
97.96% MNIST and 94.80% Fashion; with the same training-only BN reset they
score 97.48% and 93.82%. No merged condition was selected or tuned from these
results. Full fit does not uniformly help: on MNIST, the first-block row
falls below equal means and the scalar baseline. Half fit's first-block
Fashion result is 75.94%; its A/B accuracies are 77.76/74.12%.

All native exports matched the trained sources exactly on the probes.
Uncompressed, oracle duplicate, automatic official duplicate and strict
reload checks all passed. Across structured candidates, maximum shared hidden
relative RMS is 6.28e-7 and maximum output probability-invariance MSE is
2.50e-12. Scalar output invariance MSE ranges from 9.24e-4 to 1.39e-1. Its
canonical-regular hidden diagnostic is not an exhaustive search over actions.

Sharing the stem preserves useful performance. Adding the first shared block
causes a pronounced accuracy drop in scalar and structured methods. This
locates the incremental loss at the new shared nonlinear residual computation,
but does not identify whether matching, normalization or another transported
operation dominates it. Symmetry checks passing do not establish function
preservation under this compression.

### Per-task and joint validation accuracy

**Mnist**

| Method | Boundary | A | B | Task mean | Joint |
|---|---|---:|---:|---:|---:|
| unmerged | two full sources | 99.60% | 96.32% | 97.96% | 91.90% |
| unmerged_bn_reset | two full sources | 99.48% | 95.48% | 97.48% | 91.04% |
| official_scalar | stem | 98.76% | 87.72% | 93.24% | 83.29% |
| official_scalar | stem + block 1 | 50.60% | 43.82% | 47.21% | 28.09% |
| equal_mean | stem | 97.60% | 86.88% | 92.24% | 79.04% |
| equal_mean | stem + block 1 | 45.80% | 68.56% | 57.18% | 35.90% |
| fit_half | stem | 99.24% | 93.08% | 96.16% | 87.68% |
| fit_half | stem + block 1 | 52.72% | 50.56% | 51.64% | 32.12% |
| fit_full | stem | 99.16% | 93.56% | 96.36% | 87.94% |
| fit_full | stem + block 1 | 47.44% | 43.68% | 45.56% | 26.02% |

**Fashion Mnist**

| Method | Boundary | A | B | Task mean | Joint |
|---|---|---:|---:|---:|---:|
| unmerged | two full sources | 92.60% | 97.00% | 94.80% | 70.84% |
| unmerged_bn_reset | two full sources | 91.84% | 95.80% | 93.82% | 79.62% |
| official_scalar | stem | 80.14% | 89.52% | 84.83% | 65.94% |
| official_scalar | stem + block 1 | 55.58% | 67.65% | 61.61% | 38.03% |
| equal_mean | stem | 86.52% | 92.84% | 89.68% | 74.02% |
| equal_mean | stem + block 1 | 70.36% | 71.00% | 70.68% | 51.76% |
| fit_half | stem | 88.88% | 93.36% | 91.12% | 77.36% |
| fit_half | stem + block 1 | 77.76% | 74.12% | 75.94% | 58.32% |
| fit_full | stem | 90.20% | 93.08% | 91.64% | 77.88% |
| fit_full | stem + block 1 | 69.76% | 72.68% | 71.22% | 54.28% |

### FLOPs and interpretation

The computational counts are identical across datasets and map methods at a
fixed boundary. They include explicit boundary decoders and transported skip.

| Construction, both heads evaluated | MFLOPs / image | Change versus unmerged pair |
|---|---:|---:|
| Unmerged pair | 265.88 | reference |
| Shared stem | 266.81 | +0.35% |
| Shared stem + block 1 | 250.34 | -5.85% |

Stem-only sharing adds a small cost because its two explicit boundary
1x1 decoders cost more than the saved lifting convolution. The first shared
block saves 5.85% arithmetic. These are convolution/matrix-product counts,
not latency measurements. At the block boundary, structured tensor models
have 769,912 parameters versus 780,898 in the similarly exported source pair;
native steerable coefficient counts are not the comparison denominator.
Full-job times were 1:13 MNIST / 1:09 Fashion, plus GPU integration checks.

### Official graph audit and controlled matching-location test

On the user's request, implement these two checks before changing the
residual stream's tying rule. The tied-stream construction remains intact.

**Full official graph audit.** `common.zipit_reference.official_graph()` loads
the pinned author's ResNet graph, ResNet-20, metric classes, `ModelMerge` and
recursive `MergeHandler` unchanged. Optional plotting/profiling entry points
are unused. Compare the complete engine's transformed model against an
independent algebraic assembly using our `transport_conv`/`transport_norm`.
The fixture has all three stages, nine basic blocks, identity and projection
shortcuts, and twelve map sites. Width .25 and synthetic RGB inputs keep this
an execution audit, not a reproduction of paper accuracy. Use nontrivial BN
affine/stats and three map cases: corresponding means, unequal clusters with
within-source merges, and maps selected by the official greedy matcher.
Compare floating state and logits; also check integer batch counters.

The initial audit found float/logit agreement at numerical precision but a
batch-counter difference: our BN helper copied the first source's counter,
while the official engine averages counters. Align this bookkeeping. Counters
are reset by our evaluation's BN recalibration, so this correction is not a
predicted explanation of the accuracy loss. Full input-control reproduction
below tests that explicitly. The audit covers the author's postactivation
architecture and our operator arithmetic; it does not assert that the
preactivation experiment is architecturally identical to their ResNet.

**Controlled location comparison.** On each existing source pair, compare:

| Condition | Stream statistics | Branch-hidden maps |
|---|---|---|
| Input control | `blocks.0.relu1`, as before | Frozen first-experiment maps for all four methods |
| Output matching | `blocks.1.relu1`: next BN/ReLU after the first sum | Exactly the same frozen maps |

The hidden observations must be bitwise identical across both new runs, and
both hidden merge/unmerge matrices must match the frozen references exactly.
The stream map remains tied at the stem and residual sum. Keep the decoder
before suffix BN, the literal shortcut M U, all calibration budgets, map
algorithms, ridge/strengths, two sharing boundaries, BN reset, source
checkpoints and validation split fixed. Output stream fits use their new
stream moments/partition; hidden fits and their equal-mean BN affine
initialization remain frozen. Running statistics are recalibrated per model,
as before. Reproduce all ten old input-control rows and saved logits/labels
before interpreting output-location comparisons. The full comparison verifies
unchanged convolution/matrix-product FLOPs across locations.

The two source references, four methods and two boundaries give twenty full
rows per dataset. GPU integration gates use small subsets (sixteen merged
rows), whose accuracies are not estimates. Twelve CPU source/merge tests and
the trained-MNIST CPU integration comparison pass. Receipts are under
`results/stage2/residual_mnist_c4/location_cpu_preflight_20261105/`, including
`official_graph_audit.json` and hidden-statistics/map identity checks.
No sources or additional seeds are trained.

Submitted 2026-11-05: GPU integration array **28924135**, then full comparison
array **28924137** after both integration tasks succeed. Indices 0/1 are
MNIST/Fashion; tag `20261105T145341Z`. Full output roots are
`results/stage2/residual_<dataset>_c4/merge-location_20261105T145341Z/`.
Receipt: `results/stage2/residual_location_launch_20261105T145341Z/submission.json`.
Implementation commit `0509c0d`; no source recipe or checkpoint changes.
Both arrays were accepted with the existing low-budget warning. Final metrics
and full saved-prediction reproduction were pending at submission; both have
since completed as recorded below.

### Controlled location results — completed

Both integration tasks (28924135) and full tasks (28924137) completed with
exit zero. Each full dataset comparison contains twenty rows: two locations,
each with two unmerged references and eight compressed candidates. All input
control accuracies and saved logits/labels reproduce the first experiment.
Hidden statistics are bitwise identical between locations; hidden merge and
unmerge matrices are bitwise identical to the frozen original maps. Thus the
counter correction has no observed predictive effect after BN reset.

The complete official graph audit passes in both jobs, including integer
counters; maximum logit discrepancy is 4.77e-7. This is the supported author's
postactivation model audit, not proof that all approximations in our
preactivation compression preserve source functions.

**Shared stem plus first block: task-aware validation mean.**

| Method | MNIST input | MNIST output | Fashion input | Fashion output |
|---|---:|---:|---:|---:|
| Scalar ZipIt matcher + adapter | 47.21% | 64.24% | 61.61% | 67.74% |
| Equivariant equal means | 57.18% | 43.78% | 70.68% | 60.38% |
| Equivariant half fit | 51.64% | 49.24% | 75.94% | 69.90% |
| Equivariant full fit | 45.56% | 53.32% | 71.22% | 68.76% |

Scalar block accuracy improves +17.03 pp MNIST and +6.13 pp Fashion. This
recovers part of the weak scalar baseline through a matching-location change.
Structured equal/half/full block deltas are -13.40/-2.40/+7.76 pp on MNIST
and -10.30/-6.04/-2.46 pp on Fashion. Hence output matching does not provide a
consistent fix for our equivariant methods. Under the output-matching rule,
none of the structured variants matches scalar accuracy on this MNIST pair;
Fashion half/full remain comparable to scalar while preserving symmetry.
Do not select a different best condition per dataset and report it as a fixed
validated method. All rules here are exploratory, one pair per dataset.

**Shared stem only: task-aware validation mean.**

| Method | MNIST input | MNIST output | Fashion input | Fashion output |
|---|---:|---:|---:|---:|
| Scalar ZipIt matcher + adapter | 93.24% | 57.64% | 84.83% | 82.88% |
| Equivariant equal means | 92.24% | 61.84% | 89.68% | 88.00% |
| Equivariant half fit | 96.16% | 66.78% | 91.12% | 88.22% |
| Equivariant full fit | 96.36% | 72.92% | 91.64% | 86.34% |

Every stem-only candidate loses accuracy when assigned the output-derived
stream map. For example, MNIST full fit falls from 96.36% to 72.92%.
The location choice therefore trades off performance at different parts of
the shared block. This suggests investigating the one-map input/output tie;
it does not prove that this tie is the only or principal cause of loss.

Structured output-location candidates retain hidden relative RMS <=5.99e-7
and output probability-invariance MSE <=4.22e-12. Every duplicate/transport
and reload gate passes. At a fixed sharing boundary, convolution/matrix-product
FLOPs are identical between matching locations: stem-only +0.35%, first block
-5.85% relative to both exported sources. No inference latency measured.
Full comparison jobs each took 1:59, plus 0:49/0:48 integration checks.

Per-task/joint numbers, predictions, maps and checks are under the nested
`input/` and `output/` directories of each dataset's
`merge-location_20261105T145341Z/` output. All forty prediction rows were independently verified for class counts,
per-task/joint accuracy and invariance, along with original control logits,
source hashes and fixed hidden maps/statistics. Verification reuses saved
predictions; receipt:
`results/stage2/residual_location_launch_20261105T145341Z/verification.json`.
No new jobs submitted in this check.

### Preserve regular representations while relaxing the coefficients of M

The user prefers retaining the original feature representation, while using
the broader map family motivated by the meeting notes. The next comparison
therefore makes **canonical regular outputs** the preferred construction;
mixed smaller orbits remain a recorded ablation. Each original specialist has
six C4 regular fields at the tested interfaces. Concatenation has twelve;
the merged interface has six, exactly the 24-dimensional action of either
specialist, rather than a mixture of smaller orbit types. This does not claim
that the 48-dimensional direct sum is equivalent to 24 dimensions.

Write the canonical left-regular action as L_g. Require

\[
 \rho_\oplus(g)=I_{12}\otimes L_g,\qquad
 \rho_*(g)=I_6\otimes L_g,\qquad
 M\rho_\oplus(g)=\rho_*(g)M,\qquad
 U\rho_*(g)=\rho_\oplus(g)U.
\]

The implementation first uses the same group-closed Ward objective, constrained
to regular output orbits. It explicitly reorders every output orbit into the
canonical group order and checks the action against I_6 tensor L_g for every
group element. Both stream AND branch-hidden interfaces use six regular
fields. No mixed hidden map is silently retained.

This representation restriction does **not** restrict fitted coefficients to
one selected right shift or a scalar identity block. For each output/source
field pair a,b, a general admissible block has the weight-sharing law

\[
 M_{ab}[h,k]=c_{ab}(h^{-1}k).
\]

For C4 these are arbitrary real circulant 4x4 blocks: the four coefficients
in the identity row determine the other rows. There are 6x12 such blocks.
Equal means use a sparse whole-field assignment initializer. Half/full fitting
uses the existing raw-moment anchored decoder regression, followed by
M=U^dagger, with strengths .5/1 and relative ridge 1e-4. It can mix multiple
source fields and group phases while keeping the same canonical action.
Both M and U are audited for their full intertwiner equations, inverse/rank
conditions and identity-row weight sharing. Learned negative/dense coefficients
are allowed. This implements the freedom in the notes within fixed regular
representations; the regression objective itself is our algorithmic choice.

**Controlled comparison.** Reuse the exact cached natural-source activation
statistics from both locations in the completed matching-location experiment.
For each location, compare regular equal/half/full with the corresponding
cached mixed results at both sharing boundaries, with identical source hashes,
widths, statistics, BN-reset data and evaluation. Both interfaces must be
rematched under the regular restriction; the input and hidden activation
statistics themselves remain bitwise unchanged. Keep stream tying and decoder
placement unchanged. No new matching site, source training, optimizer, seed,
width or hyperparameter is introduced. Canonical BN uses the same regular
normalization sets as the source. Full scalar and unmerged controls must
reproduce their cached logits/accuracies. FLOP counts must agree at each
boundary. The implementation still uses tensor-export checkpoints; retaining
the action does not claim a new native escnn coefficient checkpoint.

Each dataset's new full work has twenty rows: twelve regular candidates and
eight scalar/source controls across the two locations. Twelve cached mixed
rows are joined into the comparison report (32 rows total), without being
counted as new runs or independent seed observations. Cached statistics,
canonical actions, coefficients/phase counts, per-task/joint accuracy,
equivariance, reload and resources are recorded. Integration gates use the
full cached statistics/maps but only 128 BN-reset images and 32 validation
examples, so their accuracies are execution checks only.

Fourteen CPU tests pass. The trained-MNIST integration comparison also passes
at both locations, including automatic duplicate recovery for both the official
scalar matcher and regular Ward matcher, full-group equivariance, strict reload
and exact cached-statistics identity. All structured maps have orbit sizes
[4,4,4,4,4,4]. On this integration fixture, half/full M use multiple phase
coefficients in all 72 active field-pair blocks at both interfaces; equal-mean
M has twelve active single-phase blocks. Thus dense fitting is demonstrably
broader than the original sparse assignments while retaining regular actions.
Receipt: `results/stage2/residual_mnist_c4/regular_cpu_preflight_20261105/`.
Full validation and scalar/source reproduction subsequently completed; see below.

Submitted 2026-11-05: GPU integration array **28925978**, then full comparison
array **28925980** after both integration tasks succeed. Indices 0/1 are
MNIST/Fashion; tag `20261105T155155Z`. Results go to
`results/stage2/residual_<dataset>_c4/merge-regular_20261105T155155Z/`.
Receipt: `results/stage2/residual_regular_launch_20261105T155155Z/submission.json`.
Implementation commit `5bff2d7`. Both arrays were accepted with the existing
low-budget warning. No new source training, seed sweep or untied-map test.

#### Completed regular-representation comparison

Both GPU checks and full comparisons completed successfully (full jobs 1:58
MNIST / 1:59 Fashion). Each dataset has twenty newly evaluated rows plus twelve
cached mixed rows. Both interfaces keep exactly six regular C4 fields; half/full
M has multiple phase coefficients in all 72 field-pair blocks. Source statistics,
checkpoints, widths and convolution/matrix-product FLOPs are fixed.

**Task-aware mean validation accuracy, stem plus first block shared:**

| Method | MNIST input matching | MNIST output matching | Fashion input matching | Fashion output matching |
|---|---:|---:|---:|---:|
| Scalar matcher + adapter | 47.21% | 64.24% | 61.61% | 67.74% |
| Mixed equal means | 57.18% | 43.78% | 70.68% | 60.38% |
| Regular equal means | 60.06% | 63.60% | 66.54% | 64.48% |
| Mixed half fit | 51.64% | 49.24% | 75.94% | 69.90% |
| Regular half fit | 56.42% | 70.14% | 67.98% | 67.68% |
| Mixed full fit | 45.56% | 53.32% | 71.22% | 68.76% |
| Regular full fit | 47.60% | 72.82% | 74.56% | 74.36% |

Output matching plus regular full fit is the same rule on both datasets:
MNIST A/B 72.76/72.88%, mean 72.82%, joint 52.90%; Fashion A/B
71.88/76.84%, mean 74.36%, joint 53.68%. Relative to mixed full fit at
that location, task means rise 19.50 and 5.60 percentage points. Relative to
the same-location scalar control they rise 8.58 and 6.62 points. These are
exploratory comparisons on existing validation sets, not independent evidence
that choosing this rule generalizes.

With input matching and only the stem shared, regular equal/half/full score
91.38/96.10/96.52% MNIST and 90.80/91.32/91.36% Fashion. Preserving regular
fields retains useful stem performance. Output-matched stem means are lower
(regular full fit 65.00% MNIST / 86.36% Fashion); one tied map still trades
off stem and block behavior. Regular constraints do not improve every setting:
input-matched Fashion half fit loses 7.96 points versus mixed.

All 64 saved prediction rows independently verify (40 new, 24 cached) for
class counts, task/joint/raw-joint accuracy and invariance. Source hashes,
bitwise cached moments, canonical actions and all 24 structured interface maps
verify. Scalar/source controls reproduce cached predictions; automatic official
and regular duplicate recovery, transport and strict reload gates pass. Maximum
regular hidden relative RMS is 6.51e-7, output invariance MSE 2.87e-12.
This verification reuses saved predictions, without fresh forward inference.
Receipt: `results/stage2/residual_regular_launch_20261105T155155Z/verification.json`.

These results support retaining the original representation with dense
equivariant coefficients. They do not establish that smaller mixed orbits are
invalid or that representation type alone explains the difference: matching
partitions and BN orbit tying also change. One pair per dataset, validation only.
Five later blocks and both task heads remain separate; first-block FLOPs stay
250.34M per image, 5.85% below the unmerged pair. No new jobs submitted.

### Five-pair replication

Extend the completed pilot to all five configured independent pairs on both
datasets: task-A initialization r and task-B initialization 10000+r, r=0..4.
Reuse pair 0 checkpoints and completed comparisons; train only the sixteen
missing specialists for r=1..4 using the identical 31-epoch source recipe.
No source code, config, class split, augmentation or checkpoint-selection
rule changes. No additional merging hyperparameter search is introduced.

Repeat both input/output matching locations and stem/stem-plus-block boundaries
for scalar, mixed equal/half/full, and regular equal/half/full. Regular outputs
always have six canonical C4 fields at BOTH interfaces and retain the dense
right-group-convolution coefficient family. Within each pair the regular/mixed
comparison uses bitwise identical cached source moments, and scalar/source
controls must reproduce saved predictions. Automatic duplicate recovery,
native export, uncompressed transport, equivariance and strict reload gate each
full pair. Every merge is evaluated on the entire 5,000-example validation union
and all four C4 rotations; the test split remains unused.

Use regular full fit with output matching and the first block shared as the
pilot-motivated focal comparison, reporting scalar under that same location.
Keep all predefined conditions visible and report each task, task mean, joint
accuracy, symmetry and resources for every pair, then mean and sample standard
deviation across the five pairs. Pair 0 motivated this choice; the four new
pairs assess initialization variability, not a new independent dataset.
Per-pair artifacts live under `merge-pairs_<tag>/seed_<r>/`; the original
pair-0 artifacts remain under `merge-regular_20261105T155155Z/`.

Submitted 2026-11-05: GPU integration array **28927320**, then sixteen-source
training **28927321**, then eight-pair comparison **28927322**, each gated by
success of the entire preceding array. Tag `20261105T165418Z`, at most two
A100s per active stage, twenty-minute limits and invalid-dependency cancellation.
Fifteen CPU tests pass, including correct nonzero-pair loading and rejection of
mislabelled seeds; both original source protocols remain compatible. Receipt:
`results/stage2/residual_pairs_launch_20261105T165418Z/submission.json`.
Implementation commit `909779b`. Slurm accepted all arrays with its existing
low-budget warning. All arrays subsequently completed; see results below.

#### Five-pair results — verified 2026-11-06

All sixteen new sources and eight new comparisons completed with exit code
zero. Including reused pilot pair 0, there are five prescribed pairs per
dataset. Source training took 4:30–5:02 per specialist; comparisons 3:57–4:13
per pair. Evaluation uses all four C4 actions on the 5,000-example validation
union. Percentages below are mean +/- sample standard deviation across seeds.

**Stem plus first block shared, output matching throughout:**

| Method | MNIST task mean | Fashion task mean | MNIST joint mean | Fashion joint mean |
|---|---:|---:|---:|---:|
| Scalar matcher + adapter | 62.44 +/- 9.10 | 52.43 +/- 11.09 | 43.86 | 35.79 |
| Mixed equal mean | 61.37 +/- 13.00 | 58.92 +/- 12.48 | 43.64 | 41.66 |
| Mixed half fit | 66.19 +/- 13.18 | 62.34 +/- 14.76 | 48.02 | 44.83 |
| Mixed full fit | 68.35 +/- 10.78 | 66.28 +/- 6.80 | 50.86 | 47.96 |
| Regular equal mean | 64.92 +/- 5.83 | 61.20 +/- 12.82 | 46.34 | 43.30 |
| Regular half fit | 70.69 +/- 4.49 | 64.22 +/- 11.53 | 53.39 | 46.44 |
| Regular full fit | 73.96 +/- 8.02 | 66.04 +/- 8.46 | 57.04 | 46.71 |

Regular full fit exceeds scalar task mean on all ten pairs, including all
eight new pairs: mean improvement 11.53 pp MNIST / 13.60 pp Fashion. Against
mixed full fit it improves three MNIST and two Fashion pairs, with one Fashion
tie; its mean is 5.62 pp higher on MNIST and 0.25 pp lower on Fashion. Keeping
the original regular representation with dense coefficients is competitive
with mixed representations here. Matching partitions and BN orbit tying also
change, so this comparison does not isolate a single causal mechanism.

**Each pair, output-matched first block:**

| Pair | MNIST scalar | MNIST regular full | Fashion scalar | Fashion regular full |
|---|---:|---:|---:|---:|
| 0 (pilot) | 64.24 | 72.82 | 67.74 | 74.36 |
| 1 | 59.13 | 72.34 | 50.02 | 69.82 |
| 2 | 51.29 | 76.28 | 46.32 | 67.00 |
| 3 | 61.26 | 63.06 | 58.83 | 67.12 |
| 4 | 76.27 | 85.32 | 39.26 | 51.88 |

Regular full fit's mean task-A/B accuracies are 85.02/62.90% MNIST and
60.57/71.50% Fashion. Raw source pair means are 97.70 +/- 0.21% /
94.67 +/- 0.19%; with the common BN reset, 97.34 +/- 0.18% / 93.76 +/- 0.28%.

**Stem-only, input matching:** scalar means are 92.33 +/- 2.19% MNIST /
82.22 +/- 5.02% Fashion; regular full fit 96.36 +/- 0.69% / 91.24 +/- 1.61%;
mixed full fit 96.60 +/- 0.34% / 91.88 +/- 1.27%. These are different shared
boundaries/matching locations from the first-block table. Input-matched block
merging remains weaker: regular full fit means 49.53% / 56.38%, versus
output-matched 73.96% / 66.04%. All predefined conditions remain in the report.

All 320 saved prediction rows independently verify class counts,
task/joint/raw-joint accuracy and invariance. Twenty source hashes and 120
regular interface maps verify full-group intertwiners and identity-row weight
sharing. Both interfaces retain six canonical regular fields. Cached source
statistics are bitwise identical, scalar/source controls reproduce, and
native export, uncompressed transport, automatic duplicate recovery and strict
reload gates pass. Regular hidden relative RMS <=9.18e-7, output probability
invariance MSE <=5.05e-12. Verification reuses saved predictions without a
fresh model forward pass.

`results/stage2/residual_pairs_launch_20261105T165418Z/` contains `summary.json`
(all 320 rows and grouped means/sample standard deviations), `report.md`
(all locations, boundaries, tasks, joint and seed tables), and
`verification.json`. Source/merged checkpoints and predictions remain in their
dataset/pair directories. Pair 0 motivated the focal rule; the four new pairs
assess initialization variability on the same validation split. Five later
blocks and both task heads remain separate. First-block FLOPs stay 250.34M/image
(-5.85% versus unmerged), stem-only 266.81M (+0.35%). No latency measurement
or test-set evaluation. No new jobs submitted during this check.

### Next depth: the complete first stage

Extend the existing partial-merge depth curve from a shared stem (zero blocks)
and stem plus one block to **stem plus both first-stage identity blocks**.
This is five shared convolutions instead of one or three. Stop immediately
before the first width-changing projection, retaining four later blocks and
each original task head. Reuse all twenty trained specialists, five pairs on
each dataset. The source recipe and checkpoints are unchanged.

Keep one tied stream map M_s,U_s through the stem and both residual sums.
Each shared block j=1,2 has its own branch-hidden map M_hj,U_hj. Transport

\[
 W_{j,1}^*=M_{h_j}W_{j,1}^{\oplus}U_s,\qquad
 W_{j,2}^*=M_sW_{j,2}^{\oplus}U_{h_j},\qquad
 K_j^*=M_sU_s.
\]

Each skip acts on the raw block input. Keep both explicit K_j and decode with
the appropriate source slice of U_s before the first retained projection
block's BN/ReLU. The projection block itself remains a native source suffix;
its main and shortcut paths receive the same decoded source coordinates.
The first two source blocks are physically removed from each suffix.
The regular variants keep six canonical C4 fields at all THREE interfaces
(stream and two branch-hidden sites), allowing the existing dense circulant
coefficients. Matching actions, normalization sets, additions and decoders then
meet the same theorem conditions as the one-block construction.

Compare the same scalar, mixed equal/half/full and regular equal/half/full
methods at both stream matching sites. Input remains `blocks.0.relu1`;
output becomes `blocks.2.relu1`, the next BN/ReLU after the complete stage.
Branch observations are `blocks.0.relu2` and `blocks.1.relu2`; both hidden
maps/statistics are frozen between input/output comparisons. At input matching,
the old stream and first-hidden statistics and all corresponding maps must
reproduce the earlier depth experiment exactly. Regular and mixed variants
reuse identical cached moments. Source controls reproduce saved predictions.

Reuse the completed zero/one-block results and append only the newly evaluated
two-block rows. Report the depth curve for task-aware and joint accuracy,
per-task results, seed mean/sample standard deviation, symmetry and actual
FLOPs, including both skip matrices and boundary decoders. All four C4 actions,
1,024 training calibration images, 4,096 BN-reset images and full 5,000-image
validation union remain fixed. No source training or hyperparameter search.

Before independent comparisons, gate native export and uncompressed/oracle
duplicate recovery through TWO blocks, automatic duplicate matching at all
three interfaces, group action/weight sharing, projection-boundary ordering,
strict checkpoint reload and FLOP accounting. Seventeen CPU tests pass;
trained-checkpoint integration is checked separately. No new shared projection
or width-changing interface is introduced at this depth.

The trained-MNIST CPU integration passes both locations, all fourteen execution
rows, automatic matching recovery at all three interfaces, fixed hidden
maps/statistics and regular action checks. Tiny integration accuracies are
not estimates. Full earlier-input reproduction and full-validation source
prediction controls are additionally gated by the full runs.
Submitted 2026-11-06: GPU integration **28939294**, indices 0,5 for pilot
MNIST/Fashion, then full **28939295**, indices 0–9 for all ten pairs, after
both checks succeed. At most two A100s, twenty-minute limits,
invalid-dependency cancellation. Tag `20261106T093708Z`, implementation
`82daea7`. Receipt/source hashes:
`results/stage2/residual_depth_launch_20261106T093708Z/submission.json`.
Slurm accepted both arrays with its existing low-budget warning. Full outputs
go to `residual_<dataset>_c4/merge-depth_<tag>/seed_<r>/` and contain 46
depth-curve rows (32 cached, fourteen new non-control rows), plus eighteen
new depth-two/control rows in `depth2_results.json`. Both GPU checks succeeded
and all ten full comparisons subsequently completed; see results below.

#### Complete-first-stage results — verified 2026-11-06

Both GPU gates and all ten full comparisons completed with exit code zero.
Full tasks took 2:12–2:26 each. This adds two-block results to the frozen
zero/one-block depth curve on the same five pairs per dataset. Values below
are percent, task means +/- sample standard deviation; joint columns are
five-pair means. All use output matching at the new shared boundary.

| Method | MNIST task mean | Fashion task mean | MNIST joint | Fashion joint |
|---|---:|---:|---:|---:|
| Scalar matcher + adapter | 47.93 +/- 7.84 | 47.77 +/- 15.55 | 31.65 | 30.78 |
| Mixed equal mean | 51.91 +/- 7.93 | 47.00 +/- 18.95 | 35.05 | 30.28 |
| Mixed half fit | 59.91 +/- 5.57 | 52.29 +/- 20.41 | 41.91 | 36.37 |
| Mixed full fit | 63.67 +/- 4.84 | 55.26 +/- 17.08 | 45.57 | 38.74 |
| Regular equal mean | 52.12 +/- 4.48 | 46.87 +/- 14.45 | 35.82 | 30.30 |
| Regular half fit | 60.87 +/- 4.54 | 54.69 +/- 14.01 | 43.74 | 37.50 |
| Regular full fit | 66.11 +/- 6.92 | 57.86 +/- 12.38 | 47.88 | 40.21 |

Regular full fit has a higher task mean than scalar on all ten pairs. Its
joint sample standard deviations are 7.07 pp MNIST / 11.51 pp Fashion.
Relative to one output-matched block, regular full-fit means fall
73.96->66.11% MNIST and 66.04->57.86% Fashion (7.86/8.18 pp). Joint means
fall 57.04->47.88% and 46.71->40.21%. Scalar also degrades with the added
depth. The stream map is rematched at each output boundary, so this is a
comparison of complete depth-specific constructions rather than an isolated
effect of adding one block with every map frozen.

Under input matching the original stream and first-hidden maps/moments are
exactly fixed, yet regular full-fit task means also decrease from one to two
blocks: 49.53->37.74% MNIST and 56.38->40.99% Fashion. Thus loss persists
when earlier maps are held fixed. It remains unresolved how much is due to
the tied stream subspace, new branch compression, normalization or compounded
nonlinear approximation. Passing symmetry/recovery controls establishes
structural correctness rather than preservation of independent source functions.

All methods at two blocks use 233,870,352 convolution/matrix-product FLOPs
per image, including two transported skips and two explicit boundary decoders:
12.04% below the unmerged pair, versus 5.85% at one block. Pointwise BN/ReLU
are excluded; no runtime latency measured. Four native blocks and each task
head remain separate. Both source stems and first-stage blocks are removed
from the suffixes; the shared first stage executes once.

All 180 newly compared prediction rows independently verify class counts,
task/joint/raw-joint accuracy and invariance. All 320 cached curve rows are
unchanged. Twenty source hashes and 180 regular interface maps verify;
regular/mixed moments are identical, both branch-hidden maps/moments stay
fixed across sites, old input interfaces reproduce exactly and source
predictions reproduce. Six canonical regular fields remain at all three
interfaces. Regular hidden relative RMS <=1.56e-6, output probability
invariance MSE <=5.72e-12. Native export, uncompressed/oracle/automatic
duplicate recovery, strict reload and full graph audit gates pass.

Full depth curves, per-task/joint means and standard deviations, and each
pair are saved under `results/stage2/residual_depth_launch_20261106T093708Z/`
in `summary.json` (all 460 curve rows), `report.md` and `verification.json`.
Verification reuses saved predictions without fresh model forward inference.
Five pairs per dataset, validation only. No source training or new jobs
submitted during this results check.

### Full backbone merge: all six blocks and final normalization

The user requested a fully shared architecture rather than stopping at stage 1.
Use one stem, all six residual blocks, both projection shortcuts, one final
BN/ReLU and one spatial pool. Only two linear task readouts remain; there are
no task-specific convolutional suffixes, nonlinearities, normalizers or runtime
boundary decoders. For the regular variants, the three stage actions are
exactly those of one specialist: 6/12/24 C4 regular fields (24/48/96 scalar
coordinates). Nine maps are needed: three stage streams and six branch-hidden
interfaces. At each interface, concatenate the source spaces and compress to
one original source width. Dense circulant blocks remain allowed in M and U.

Let s_in and s_out denote a block's input/output stages. They agree at identity
blocks, while blocks 3 and 5 (one-based) increase width and downsample. Use

\[
 W_{j,1}^*=M_{h_j}W_{j,1}^{\oplus}U_{s_{\rm in}},\qquad
 W_{j,2}^*=M_{s_{\rm out}}W_{j,2}^{\oplus}U_{h_j}.
\]

For identity shortcuts keep the literal M_s U_s on the raw block input.
For a projection, use M_out W_skip^oplus U_in, with the source stride, acting
on the SAME preactivated BN/ReLU input as its main branch. BN1 uses the input
stream's action/affine initialization; BN2 uses the branch-hidden action.
Each sum lands in the output stage's action. Dense fits keep the same
equal-mean BN affine initialization and training-only statistics reset.

**Fully shared readout.** Put the final normalization/ReLU in the shared
backbone. Let z be its output, U_3,t the last decoder's source-t block,
P_t the original mean over four group coordinates per field, and H_t,b_t
the original five-class linear head. Precompute

\[
 H_t^*=H_t P_t U_{3,t},\qquad
 \ell_t=H_t^*\operatorname{mean}_{x,y}z+b_t.
\]

Here H_t is 5x24, P_t is 24x96 and U_3,t is 96x96 at compressed width;
H_t^* is 5x96. Spatial averaging commutes with this linear transport.
For structured maps, P_t rho_source=P_t and U_3,t rho_3=rho_source U_3,t,
so H_t^* rho_3=H_t^*: both readouts are invariant. This also defines a direct
scalar ZipIt control without forcing its head weights to have regular-group
tying. Both variants use the same expanded linear-readout layout. All final
decoding is absorbed into those weights, not applied to runtime features.
The two head matrices could equivalently be concatenated into one ten-logit
linear readout. Predictive preservation remains empirical under compression.

**Frozen comparisons.** Reuse all ten trained pairs, the same seven scalar/
mixed/regular equal/half/full variants, strengths .5/1, relative ridge 1e-4,
1,024 calibration images, 4,096 BN-reset images and full 5,000-image validation
union with all C4 actions. Stage-output matching sites are `blocks.2.relu1`,
`blocks.4.relu1`, `final_relu`. Stage-input-width controls use
`blocks.0.relu1`, `blocks.3.relu1`, `blocks.5.relu1`; for widening stages this
is the first BN/ReLU at the new width after their projection block.
Hidden sites are `blocks.0.relu2` through `blocks.5.relu2`.

All six hidden moments/maps are fixed across matching locations; reuse their
passed duplicate fixtures only after bitwise raw-moment equality is checked.
Regular/mixed candidates share the exact same source statistics. The earlier
first-stage stream and both hidden maps/moments must reproduce the completed
two-block experiment at each location. Earlier depths are cached; full-depth
rows are appended. No source training or merging hyperparameter search.

**Gates.** Test uncompressed concatenated recovery through all six blocks and
both projections, oracle duplicates, and separate automatic scalar/regular
duplicate matching at all nine interfaces. Full runs also compare the
uncompressed full network's entire validation logits to saved source logits.
Check all three stage actions, final head intertwiners, group invariance,
checkpoint reload, one-backbone structure, parameters and actual FLOPs.
Twenty CPU tests pass, including preactivated projection order, source
recovery, all six hidden sites, regular/mixed head invariance and exact FLOP
accounting. Trained-checkpoint integration is checked before GPU submission.
Task-aware and joint scores, per-task results, variability and resources are
reported using the existing evaluation convention. Native steerable basis
coefficients are not the checkpoint format; expanded tensor models are counted
against the same exported source reference as earlier experiments.

Trained-MNIST CPU integration passes all fourteen constructions at both
matching locations. Staged hidden relative RMS <=2.67e-6 and output invariance
MSE <=2.47e-12 on the tiny execution probe. Hidden maps/actions, raw moments
and duplicate fixtures are independently recomputed in that preflight and
verify exactly against reuse. These tiny accuracies are not performance
estimates. Receipt: `residual_mnist_c4/full_cpu_preflight_20261106/`.
The real-width average/copy-map resource probe records 391,294 expanded
parameters, 1,967,284 persistent-state bytes and 137,096,880 FLOPs, versus
780,898 / 3,144,448 / 265,882,176 for the exported source pair. Arithmetic
decreases 48.44%; no measured latency or predictive-performance claim follows
from this resource-only probe. Actual candidate resources are measured in full
runs. Probe: `residual_mnist_c4/full_resource_preflight_20261106.json`.

Submitted 2026-11-06: GPU integration array **28941339**, indices 0,5, then
full **28941340**, indices 0–9, after both dataset checks succeed. At most two
A100s, twenty-minute limits, invalid-dependency cancellation. Tag
`20261106T105402Z`, implementation `2b1178e`. Receipt/frozen source hashes:
`results/stage2/residual_full_launch_20261106T105402Z/submission.json`.
Outputs: `residual_<dataset>_c4/merge-full_<tag>/seed_<r>/`; each full job
saves fourteen new rows in `full_results.json` and joins the 46 cached rows
for a 60-row depth curve in `results.json`. Full source-recovery logits are
saved separately. Slurm accepted both arrays with the existing low-budget
warning. All ten jobs subsequently completed; see results below.

#### Full-backbone results — verified 2026-11-06

Both GPU checks and all ten full jobs completed with exit code zero, full jobs
4:43–5:17 each. Five pairs per dataset, full validation, all four C4 actions,
fixed output matching. Equivariant ZipIt is the regular full-fit variant; ZipIt
is the official scalar matcher with our residual adapter. Sources are original
selected checkpoints; merged readouts are transported, without refitting.
Accuracy entries below are mean +/- sample standard deviation in percent;
invariance is the mean supported-task probability MSE.

**MNIST**

| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |
|---|---:|---:|---:|---:|---:|---:|
| Model A | 0.133 | 49.77 +/- 0.03 | 99.54 +/- 0.07 | 0* | 49.77 +/- 0.03 | 6.94e-14 |
| Model B | 0.133 | 47.94 +/- 0.21 | 0* | 95.87 +/- 0.41 | 47.94 +/- 0.21 | 5.50e-13 |
| ZipIt | 0.137 | 17.28 +/- 1.61 | 33.96 +/- 1.40 | 26.58 +/- 5.33 | 30.27 +/- 2.92 | 1.81e-01 |
| Equivariant ZipIt | 0.137 | 21.92 +/- 4.55 | 37.04 +/- 13.27 | 34.39 +/- 1.74 | 35.72 +/- 6.37 | 9.06e-13 |

**Fashion-MNIST**

| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |
|---|---:|---:|---:|---:|---:|---:|
| Model A | 0.133 | 46.18 +/- 0.17 | 92.37 +/- 0.34 | 0* | 46.18 +/- 0.17 | 7.78e-13 |
| Model B | 0.133 | 48.48 +/- 0.08 | 0* | 96.97 +/- 0.16 | 48.48 +/- 0.08 | 4.58e-13 |
| ZipIt | 0.137 | 14.35 +/- 4.25 | 26.65 +/- 7.31 | 29.27 +/- 9.13 | 27.96 +/- 7.62 | 1.83e-01 |
| Equivariant ZipIt | 0.137 | 23.89 +/- 6.43 | 33.12 +/- 10.38 | 45.88 +/- 9.46 | 39.50 +/- 7.84 | 6.53e-13 |

*0 means the specialist has no head for that task's labels. It does not mean
its features were tested with a trained cross-task classifier. Source Joint
evaluates its one head on the balanced label union; Avg includes unsupported
task accuracy as zero. Source and merge FLOPs count one image and all emitted
readouts, using the same convolution/matrix-product convention.

Full sharing is more lossy than partial sharing: regular output-matched Avg/Joint
MNIST 73.96/57.04% at one block, 66.11/47.88% at two, 35.72/21.92% at six;
Fashion 66.04/46.71%, 57.86/40.21%, 39.50/23.89%. The six-block model keeps
the earlier stage's maps/moments fixed, adding newly compressed later stages
and a shared final BN/ReLU. These checks do not isolate the dominant loss
mechanism. Head refitting is a proposed separate diagnostic, not part of these
results.

The regular/full-fit primary has a higher task mean than scalar on four of
five MNIST and all five Fashion pairs. Mixed full fit is a separate ablation:
Avg/Joint 39.15/24.42% MNIST, 35.46/21.48% Fashion. Input matching gives regular
full-fit Avg 27.67% / 35.92%; both matching choices and all equal/half/full
variants remain visible in the full report. No per-seed best-method selection.

All 140 new predictions, twenty derived specialist rows, ten full-validation
uncompressed controls, twenty source hashes and 540 regular interface maps
verify. All 460 cached curve rows remain unchanged. Maximum structured hidden
relative RMS is 3.21e-6, output probability-invariance MSE 3.36e-12; full
uncompressed validation max logit error is 3.32e-5. Native export, oracle and
automatic duplicates, group weight sharing, invariant readouts, strict reload
and earlier-interface/hidden-statistics reproduction gates pass. Checkpoints
contain one six-block backbone, two linear heads and no source suffixes or
runtime decoder. Regular widths remain 6/12/24 canonical C4 fields.

Actual regular resources are 391,294 expanded parameters and 137,096,880 FLOPs
versus 780,898 / 265,882,176 for both exported sources, a 48.44% FLOP reduction.
Each specialist costs 132,941,088 FLOPs; the two source architectures are
identical, so halving the verified pair count is valid. Pointwise BN/ReLU
are excluded; latency is unmeasured.

Artifacts: `results/stage2/residual_full_launch_20261106T105402Z/report.md`
(four-row tables, all ablations and depth curves), `summary.json` (600 curve
rows, specialist rows and table statistics), `verification.json`. Verification
reuses saved predictions without fresh forward inference. Validation only,
five seed pairs per dataset. No new jobs or supervised head refitting.

### Possible later extension — untied output map, not submitted

Both tested conditions reuse one stream map at the stem and residual sum,
selecting it from either input or output preactivation statistics. This tie
is an algorithmic restriction used for an identity-style skip; equivariance itself
does not require identical maps when a transported shortcut is retained.

A focused next comparison can reuse maps already computed here: keep the
original good input map, keep the frozen branch-hidden map, and use the new
output-derived map only at the residual sum and suffix decoder. No new
matching or source training is needed. Then use

\[
 W_2^*=M_{\mathrm{out}}W_2^\oplus U_h,
 \qquad K^*=M_{\mathrm{out}}U_{\mathrm{in}},
 \qquad \text{suffix decoder}=U_{\mathrm{out}}.
\]

Each path lands in the same assigned output representation. If the input and
output maps intertwine their assigned actions, K* does too. Thus this relaxes
a matching restriction while preserving the theorem's symmetry conditions.
The skip is already an explicit 1x1 map, so it adds no new kind of operation
at this width. There is no guarantee of an accuracy gain. This experiment
would test whether forcing one input-derived subspace on the residual sum is
a principal source of loss. Keep the present results as the fixed reference.

## Compared constructions

| Method | Matching / coefficients | Normalization |
|---|---|---|
| Scalar ZipIt | Unchanged pinned official matcher, alpha .3, beta 1 | Scalar BN at merged interfaces |
| Equal means | Existing mixed group-closed Ward partition; exact means/copies | BN tied over the induced permutation orbits |
| Half fit | Same Ward partition and output actions; anchored residual regression, strength .5 | Same BN affine initialization as equal means |
| Full fit | Same partition/actions; regression strength 1 | Same BN affine initialization as equal means |

Both structured fits retain relative ridge 1e-4. The change from equal means
is the existing fitted-map method, not a newly tuned residual-specific rule.
Scalar and Ward see exactly the same scalar correlation matrices; the greedy
selection algorithms and permitted partitions differ. Scalar uses an explicit
new preactivation residual adapter, not ZipIt's original postactivation ResNet
graph. Its convolution and BN arithmetic is checked against the pinned handlers.

Each method has two boundaries: **shared stem only**, then **shared stem plus
one complete identity residual block**. The latter physically replaces the two
source stems and two first blocks by one stem and one block. Five later blocks
and each original task head remain separate. No source prefix is retained in
these compressed models. The stem-only row uses the same stream map as its
first-block counterpart, so a new matching decision does not confound that
comparison. The two independent sources before and after the identical BN reset
are references, giving ten evaluation rows per dataset.

## Activations and maps

Calibration uses 1,024 balanced training images, disjoint from validation;
BN reset uses the first 4,096 images of the same deterministic balanced list.
Use all four exact C4 rotations, 512 common spatial observations per
batch/action and FP64 raw moments, as in the sequential-CNN protocol.

There are **two** matched interfaces, both measured in the natural source models:

1. **Stream:** output of `blocks.0.relu1`, after the first block's input BN/ReLU.
2. **Branch hidden:** output of `blocks.0.relu2`, before its second convolution.

Each source has 24 scalar coordinates at both interfaces. Concatenation has
48; the compressed maps have 24 rows. Their outputs may have smaller
permutation orbits, with an explicit full C4 action, rather than only six
regular fields. The stream map is reused at the stem output and the first
residual sum. This tie makes the identity path compatible. Selecting it from
input preactivation statistics does not optimize reconstruction of the sum;
that is a deliberate initial choice, recorded for later diagnostics.

Write the stream maps as M_s,U_s and branch maps as M_h,U_h. A source pair's
branch weights are combined as block-diagonal operators W_1^oplus,W_2^oplus.
The implemented weights and shortcut are

\[
 W_{\rm stem}^* = M_s\begin{bmatrix}W_{\rm stem}^A\\W_{\rm stem}^B\end{bmatrix},
 \quad W_1^*=M_hW_1^\oplus U_s,
 \quad W_2^*=M_sW_2^\oplus U_h,
 \quad K^*=M_sU_s.
\]

Both addends have the same stream coordinates. Keep the literal shortcut
K*, including the official matcher's epsilon coefficients. It is not replaced
by an identity assertion. Nonlinearities need only respect the assigned
permutation actions; these are lossy models, not exact reparameterizations.
The structured BN normalizes over each actual action orbit and spatial sites.
Its affine initialization uses the equal-mean maps even for fitted models.

At the shared boundary, **apply each source's decoder U_s before its retained
suffix's first BN/ReLU**. It cannot generally be absorbed into the next
convolution across those nonlinear operations. These explicit fixed 1x1 maps
and K* remain in FLOP and persistent-state accounting. They do not retain
source stem/first-block computations. Source tails retain their native
regular-orbit BN and projection shortcuts, including preactivated projections.

The maps intertwine the full group actions; convolution transport, compatible
BN/ReLU, the common action at addition and intertwining boundary decoding then
give an equivariant network, as required by the theorem. This gives no
predictive-performance guarantee. The scalar control has no assigned-action
guarantee; its reported hidden error uses the canonical regular action as a
diagnostic, not proof of the absence of every possible representation.

## Correctness gates and evaluation

Before independent-source comparisons, check:

- Full native-to-tensor exports for both trained specialists under all C4 actions.
- Uncompressed concatenated reconstruction at both boundaries, preserving both
  independent source functions.
- Oracle duplicate-model transport for both sources and boundaries.
- Automatic official greedy duplicate activation recovery separately; never
  count an oracle pass as an automatic-matching pass. Failure stops the run
  before independent-source comparisons and is saved in `checks.json`.
- Literal transported shortcut coefficients, suffix decoding before BN,
  training-time orbit BN axes, fitted-map equivariance and strict checkpoint reload.

The GPU integration gate uses 128 training calibration/reset images and 32
validation examples solely to exercise every construction. Its accuracies are
not experimental estimates. The full merge job rebuilds statistics from the
frozen 1,024-image calibration and performs the 4,096-image BN reset.

Full evaluation uses all 5,000 validation examples and four actions: own-task
A/B accuracies, their mean, joint accuracy using official per-head softmax+2,
raw-logit joint accuracy, probability-invariance MSE, shared hidden relative
RMS, strict reload, parameters, persistent state, fixed-map coefficients and
one-image convolution/matrix-product FLOPs. FLOPs exclude pointwise operations;
no latency speedup is claimed. Parameter counts refer to the exported tensor
models, with the similarly exported unmerged pair as reference, not native
steerable basis-coefficient counts. Both task heads remain intact.

Outputs per dataset: `results/stage2/residual_<dataset>_c4/merge_<run_tag>/`:
protocol, source hashes, calibration indices, statistics, maps, full output
actions, checks, checkpoints, prediction tensors, results and report. A separate
`check-merge_<run_tag>/` holds integration gates. Deeper compression and seed
replication remain unsubmitted.

## Submission — 2026-11-05

- GPU integration check array: **28921323**, indices 0/1 = MNIST/Fashion.
- Full comparison array: **28921324**, same indices, after successful completion
  of both checks, with invalid-dependency cancellation.
- Run tag: `20261105T130402Z`; at most two A100s per active stage, twenty-minute
  limits. No seed replication, retraining or deeper block sharing submitted.
- Receipt: `results/stage2/residual_merge_launch_20261105T130402Z/submission.json`.
  Slurm accepted both arrays with the existing low-budget warning.
- Implementation commit: `ab788d9`. CPU checks passed before submission; GPU
  checks and final validation metrics subsequently completed; see results above.

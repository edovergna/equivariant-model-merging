# CIFAR-10 capacity and compression

Authorized 2026-11-09. Test whether increasing capacity improves
equivariant merging relative to equally fitted scalar merging. Do not
assume that the performance gap shrinks or that two pairs establish
statistical equivalence. This is a development-validation study; the test
set remains reserved.

## Completed findings, 2026-11-10

All jobs completed with exit zero. Independently recomputed all 270 metric
rows from saved predictions (zero discrepancy), verified all 18 source
hashes, 252 aggregate groups and 42 paired-difference groups. Audit:
`results/cifar10_width_launch_20261109T165619Z/verification.json`.

Full-network baseline task-average accuracy, matched seed pairs 0/1:

| Width | Native parameters/source | ZipIt | ZipIt + fit | Scalar Ward + fit | Equivariant ZipIt | Eq − fitted ZipIt (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ×1 | 87,539 | 54.50 ± 5.90 | 69.15 ± 0.27 | 66.60 ± 1.83 | 50.15 ± 9.29 | −19.00 |
| ×2 | 348,449 | 69.03 ± 0.08 | 81.79 ± 0.11 | 79.76 ± 0.16 | 76.93 ± 1.06 | −4.86 |
| ×4 | 1,390,397 | 80.13 ± 2.80 | 88.33 ± 1.12 | 88.22 ± 1.30 | 87.73 ± 1.29 | −0.60 |

Values are percent, mean ± sample SD. At ×4, baseline equivariant means
for depths 1–6 are 94.89/94.52/92.75/91.72/88.89/87.73%, versus fitted
official scalar 94.84/94.52/93.06/91.61/88.86/88.33%. All mean differences
are within 0.60 pp. Full-sharing differences in each pair are −0.475 and
−0.715 pp. The same trend holds against scalar Ward: full baseline gaps
are −16.45/−2.83/−0.50 pp, respectively.

Specialist own-task means increase from 93.37% to 94.99% to 95.82%, while
equivariant full-merge retention increases from 53.69% to 80.99% to 91.56%
of specialist accuracy (mean of per-pair ratios). This supports capacity as
a substantial contributor to the earlier merging losses; it does not
separate representation quality from capacity causally.

At ×4, full baseline merging has 67.34% joint accuracy and 2.811G FLOPs,
versus 5.452G for both sources: 48.43% arithmetic reduction. Its supported-
task probability invariance error is 5.00e-13; fitted scalar's is 7.80e-2.
The separately declared full-depth normalization correction gives 88.16%
equivariant versus 88.18% fitted scalar task-average accuracy, and 67.76%
versus 68.16% joint accuracy. This secondary condition is not substituted
for baseline points in the capacity curve.

Five-pair ×2 replication: equivariant minus fitted scalar mean gaps at
depths 1–5 are +0.022/−0.024/+0.088/−0.387/−0.144 pp. Full baseline
is 76.03 ± 2.13% versus 80.65 ± 1.47%, gap −4.62 pp; corrected full
is 78.34 ± 1.93% versus 80.98 ± 1.18%, gap −2.64 pp. Thus close partial
means persist beyond the original two pairs, while the full-depth gap at
this width remains. ×4 still has only two pairs; equivalence is not tested.

Required exact-copy, transport, reload and structured-symmetry controls
pass. In ×4 pair 1, the official initial-partition mean/copy duplicate
diagnostic fails for depths 5/6 and corrected 6, affecting three plain and
three fitted official rows; these remain flagged with daggers. Fitted-map
duplicate recovery itself was not measured by that diagnostic. Scalar Ward
and equivariant diagnostic rows pass. Invariance for all equivariant rows,
including the old narrow cases, is at most 1.53e-12. Test data remain unused.

Final figures: [compression and retention](../results/cifar10_width_launch_20261109T165619Z/summary/width_compression.pdf),
[paired capacity gap](../results/cifar10_width_launch_20261109T165619Z/summary/capacity_gap.pdf).
All source/task/joint/FLOP tables and individual-pair rows are in
`results/cifar10_width_launch_20261109T165619Z/summary/`.

## Cohorts and controlled settings

| Width relative to original | Regular fields | Scalar channels | Pairs | New training |
|---|---|---|---|---|
| ×1 | 6/12/24 | 24/48/96 | 0, 1 | None |
| ×2 | 12/24/48 | 48/96/192 | 0–4 | Pairs 2, 3, 4 |
| ×4 | 24/48/96 | 96/192/384 | 0, 1 | Both pairs |

Ten new specialists. A's initialization/training seed is the pair ID;
B's is 10000 plus the pair ID. Pair IDs 0 and 1 form the primary matched
cohort across all widths. Equal IDs do not imply identical weights or
identical random-number consumption across differently sized networks.
The five-pair ×2 analysis is supplemental and shown separately.

Keep six preactivation C4 residual blocks, ordinary five-class heads,
200-epoch SGD training, class split, validation split, augmentations,
checkpoint selection and preprocessing fixed. Width alone changes the
architecture. CLIP targets and extra depth are excluded. Three new ×2
pairs have a separate source root, preserving the original frozen
two-pair source manifest and its checkpoints.

Configs: `configs/cifar10/stage3_residual_c4_wide2_extra.json` and
`configs/cifar10/stage3_residual_c4_wide4.json`. New source roots:
`results/stage3/residual_cifar10_c4_<wide2_extra|wide4>/sources/`.

## Merging and interpretation

Use the existing four matched methods: official scalar ZipIt, official
scalar plus reconstruction fitting, unconstrained scalar Ward plus fitting,
and canonical-regular equivariant Ward plus fitting. Reuse the same
Pearson statistics, raw-moment fitting, ridge, stream tying, training-only
BN reset and residual transport. Each shared interface compresses two
source widths to one source width. Vary shared blocks from one to six;
this changes whole-model compression, not the interface compression ratio.

Primary condition is baseline normalization. Full-depth BN affine
transport plus downstream recalibration remains a separately reported
secondary condition, applied to all four methods. Do not select whichever
normalization result looks better at each width. Thirty rows/pair, 270
total; 120 existing rows are reused and 150 are new. Preserve automatic
duplicate-recovery diagnostic failures and flag affected rows; strict
source-copy, transport, intertwiner and checkpoint-reload gates still apply.

Primary scalar comparator is **ZipIt + reconstruction fit**, with the
scalar Ward control identifying the effect of the proposal rule. Plain
ZipIt remains reported. The primary quantity is the paired difference in
task-average accuracy, equivariant minus fitted official scalar, at each
width and depth. Retain individual-pair results and sample SD.

Also report joint/task accuracy, invariance, native source parameter count,
actual exported-model FLOPs, FLOP savings relative to running both sources,
and source-relative retention. Retention is merged task-average accuracy
divided by the mean of A's own-task and B's own-task accuracy; include the
absolute percentage-point loss too. This helps separate better source
performance from better retention but does not causally isolate them.
Native parameters exclude expanded filter caches; FLOPs count actual
executed exported operators. Runtime is not inferred from FLOPs.

## Jobs and artifacts

`jobs/residual_width.sh` uses `WIDTH_STAGE` and one frozen `WIDTH_RUN_TAG`:

1. `check`, array 0: new-width architecture/gradient/symmetry/reload gate.
2. `time`, array 0, after check: one full real epoch on each task; require
   1.5× the estimated 200-epoch duration to fit the four-hour source limit.
3. `train`, array 0–9%2, after time: indices 0–5 select ×2 A2/B2/A3/B3/A4/B4;
   indices 6–9 select ×4 A0/B0/A1/B1.
4. `merge-check`, array 3, after training: trained ×4 pair-zero integration
   gate; ×2 uses the previously verified same-width adapter.
5. `merge`, array 0–4%2, after the merge gate: ×2 pairs 2–4 then ×4 pairs 0–1.
6. `summary`, array 0 on CPU, after all merges: validate all frozen inputs,
   hash every source, build tables/CSV and standalone PNG/PDF curves.

Stages are sequential and use at most two A100s in total. Invalid
dependencies cancel. No idle monitoring or automatic additional sweeps.
New-width matching duration is unknown; allow up to eight hours for its
merge gate and each comparison rather than extrapolating GPU forward time
to the Python-heavy matcher. Sources retain four-hour limits; gates/timing
twenty minutes; CPU summary ten minutes. Wall limits are bounds, not
measured costs. A100 billing is 128 SBU/GPU-hour at the requested resources.
The shared account had about 28,289 SBU remaining at setup.

Frozen launch: `results/cifar10_width_launch_20261109T165619Z/`.
It contains configs, `study.json`, submission receipt and hashes. Existing
×1 and ×2 curves are already available under `existing-summary/`.
Implementation committed as `0a158d3`. Focused cohort/curve test and the
existing six-depth matched integration regression pass. The real ×4 CPU
source gate passes with 1,390,397 native trainable parameters, hidden
relative RMS 1.29e-6, maximum logit error 2.38e-7, finite gradients and
strict reload. Existing-data reporting validated 120 rows and eight source
hashes before launch.

Submitted jobs (all dependencies use `afterok`; invalid dependencies cancel):

| Stage | Job | Array | Depends on |
|---|---:|---|---:|
| New-width GPU check | 29036484 | 0 | — |
| One-epoch timing | 29036486 | 0 | 29036484 |
| Ten new source specialists | 29036487 | 0–9%2 | 29036486 |
| Trained ×4 merge gate | 29036488 | 3 | 29036487 |
| Five six-depth comparisons | 29036489 | 0–4%2 | 29036488 |
| Tables and capacity curves | 29036490 | 0, CPU | 29036489 |

Final outputs under `summary/`:

- `report.md`, `summary.json`, `curves.csv`, `complete.json`;
- `width_compression.{png,pdf}`: matched accuracy and retention versus
  relative FLOP reduction, one panel per width;
- `capacity_gap.{png,pdf}`: paired equivariant–fitted-scalar difference
  versus native source capacity, separately for each sharing depth.

Rebuild with:

```bash
python -m experiments.mnist.residual_merging width-summary \
  --study-manifest results/cifar10_width_launch_20261109T165619Z/study.json \
  --output-dir results/cifar10_width_launch_20261109T165619Z/summary
```

Output directories must be fresh. The reporter rejects missing or repeated
pairs, changed source hashes, inconsistent calibration, changed training or
merging settings, prototype readouts, test results and incomplete runs.

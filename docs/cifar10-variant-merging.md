# CIFAR source-variant merging

Authorized 2026-11-09. Evaluate both CLIP-target pairs and both width-x2
pairs using official ZipIt, official ZipIt + fitting, scalar Ward + fitting
and equivariant Ward + fitting. Compute all six shared-block depths from
one frozen full-depth map set, with the existing first-block endpoint map.
Keep the original full-depth BN correction as a separate condition for
every method. Thirty rows/pair, 120 rows across four pairs. No new training,
head fitting, test evaluation or method-specific hyperparameter selection.

Calibration, fitting objective/ridge/strength, residual transport and BN
reset remain as in the [matched comparison](matched-residual-comparison.md).
Identical full-map duplicate audits are cached across middle depths.
Wide matching may take substantially longer; GPU check/full wall limits are
one/two hours, conservative limits rather than cost estimates.

## Completed results

All source-training, gate, comparison and summary tasks completed with exit
zero. Independently recomputed all 120 rows from saved 5,000-image,
four-action predictions and verified all eight frozen source hashes:
`results/cifar10_source_variant_merges_launch_20261109T143347Z/verification.json`.
Full tables with source rows, joint/task scores, FLOPs and invariance:

- [Wide sources](../results/cifar10_source_variant_merges_launch_20261109T143347Z/summary/wide2/report.md)
- [CLIP targets](../results/cifar10_source_variant_merges_launch_20261109T143347Z/summary/clip_text/report.md)

Task-average accuracy (%), means over two independent source pairs:

| Shared blocks | Wide ZipIt | Wide ZipIt + fit | Wide equivariant | CLIP ZipIt + fit | CLIP equivariant |
|---|---:|---:|---:|---:|---:|
| 1 | 92.75 | 93.81 | 93.89 | 91.28 | 91.34 |
| 2 | 91.58 | 93.12 | 93.35 | 90.44 | 90.43 |
| 3 | 83.96 | 90.67 | 90.80 | 87.39 | 87.05 |
| 4 | 79.65 | 89.45 | 89.53 | 84.50 | 84.17 |
| 5 | 70.19 | 84.28 | 83.92 | 75.82 | 74.05 |
| 6 | 69.03 | 81.79 | 76.93 | 70.54 | 61.67 |
| 6, full BN correction | 68.31 | 81.98 | 77.61 | 71.26 | 67.56 |

All equivariant probability-invariance errors are below 1e-12. Wide
source own-task means are 94.18% (A) and 95.80% (B). At four shared blocks,
equivariant merging uses .972G FLOPs versus 1.371G for both sources, a
29.1% arithmetic reduction; latency was not measured. Wide full sharing
improves markedly over the original narrow equivariant result (50.15%,
55.81% with correction), but still trails its fitted scalar counterpart.
Through five blocks the wide fitted methods have close means; two pairs
do not establish statistical equivalence.

The CLIP-target experiment does not show an overall improvement over
ordinary targets. Output-only raw-embedding averaging, with both complete
source backbones retained, reaches 91.92% task-average / 72.51% joint;
it is a reference, not a bound. CLIP full sharing also changes the joint
readout policy, so its joint change cannot be attributed solely to hidden
compression. Official-family automatic initial-partition diagnostics fail
on 8 of 14 merged rows per method (across both pairs); they remain marked.
No wide automatic partition diagnostic fails. Required exact-copy,
transport, reload and symmetry checks pass. Test data remain untouched.

## CLIP readout contract

Source export preserves the native raw 512D embedding, local five-class
scores and global ten-prototype scores. Verify prototype bank equality,
training-class indices, source hashes and cached source predictions.
Sources score both tasks; opposite-task accuracy is measured.

Partial models retain two source embedding heads and normalize each output
before scoring its own five prototypes. Joint scoring follows the existing
multihead per-task softmax/+2 rule. Full models have one shared backbone and
one transported 512D head:

`H* = .5 (H_A P_A U_A + H_B P_B U_B)`, `b* = .5 (b_A+b_B)`.

Normalize this one embedding, then score the fixed global prototype bank.
Single-source/global and fully merged joint predictions use directly
comparable cosine scores. Per-task accuracy always restricts to five labels.
The 512 output coordinates carry the trivial group action. Regular hidden
maps and their intertwiner requirements remain unchanged.

Verify uncompressed recovery with separate source heads. Separately verify
the uncompressed full model against output-only raw-embedding averaging.
Save that averaging reference's predictions/metrics, so output fusion loss
is distinguishable from hidden compression loss. It is not an accuracy bound.
Check native/exported raw embeddings, known-copy/oracle fixtures, regular
symmetry, official transport parity and strict checkpoint reload.

## Automatic duplicate diagnostic

The real CLIP CPU check exposed an unchanged official-greedy failure on
source B seed10000, first-block stream. Four source coordinates are zero.
After correctly merging twenty active duplicate pairs, step 21 merges
`[3,27]` with `[22,46]` at positive score .053638, ahead of zero-vs-zero
scores. The completed mean/copy map loses 0.178399 relative RMS, leaving
some zero coordinates separate. Tracing exactly reproduces official M/U.
Trace: `results/stage3/cifar10_prototype_merges_cpu_gate_20261109/official_duplicate_trace.json`.

The project brief explicitly says automatic lossy greedy compression need
not satisfy duplicate recovery. New variant runs therefore report this
diagnostic separately, preserving failures and marking affected table rows
with a dagger. The diagnostic tests initial partition mean/copy maps, not
the subsequent fitted decoder. Do not label those fixtures passed. Keep
strict export, exact-copy/oracle, transport, intertwiner and reload gates.
The official algorithm/scores/penalties are unchanged. Legacy study gates
and old scientific artifacts remain unchanged.

All **35 residual tests pass**, including the prototype all-depth integration
and an inactive-field fixture reproducing the official failure. The trained
CLIP source CPU gate completes all thirty conditions and reproduces cached
source scores; automatic partition recovery remains explicitly false:
`results/stage3/cifar10_prototype_merges_cpu_gate_20261109_v2/`.
Tiny check scores are not benchmark findings.

The CLIP sources are complete. Wide sources are still training when this
comparison is prepared; queue GPU gates after training array 29024355,
then all four pair comparisons, then CPU summaries. At most two GPUs
concurrently, with invalid-dependency cancellation. Incomplete checkpoints
are never used. Job stages in `residual_matched.sh`: variant-check,
variant-study, variant-summary. Indices 0/1 select CLIP pairs 0/1; 2/3 wide
pairs 0/1. Summaries retain all requested source/merge metrics and paired
differences, separately per cohort.

Submitted tag **20261109T143347Z**, implementation **1120234**: GPU gates
**29031894** after source training 29024355, full four-pair array
**29031895** after gates, CPU summaries **29031896** after all comparisons.
Gates use indices 0,2%2; full jobs 0–3%2. All accepted with the low-budget
warning. Source hashes are recorded only for completed sources at submission;
pending wide sources receive actual hashes in their job protocols after
completion. Receipt/code/config checksums and expected reports:
`results/cifar10_source_variant_merges_launch_20261109T143347Z/submission.json`.
Results will be in that directory's `summary/{clip_text,wide2}/report.md`.
Full merges remain queued behind the remaining source training and gates.

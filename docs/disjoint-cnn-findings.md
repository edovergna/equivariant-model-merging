# Separate-task small-CNN findings — 2026-11-02

## Current reconstruction methods and full depth curve

All five source pairs and 20 additional deeper models completed. No sources
were retrained. First two maps were reused exactly from the shallow runs.
These are actual shared convolution prefixes, with separate task readouts.

| Shared convolutions | Official scalar (beta=1) | Regular reconstruction | Mixed-orbit reconstruction |
|---|---:|---:|---:|
| 2/6 | 84.80 +/- 3.26% | 83.19 +/- 3.08% | 83.79 +/- 4.90% |
| 4/6 | 59.77 +/- 6.31% | 62.25 +/- 3.89% | 59.24 +/- 4.90% |
| 6/6 | 40.80 +/- 6.84% | 45.91 +/- 3.95% | 44.53 +/- 6.10% |

Values are task-aware validation mean +/- sample SD across five pairs. The
corresponding joint accuracies (scalar / regular / mixed) are 65.83 / 65.95 /
65.74% at depth two, 39.02 / 44.22 / 41.95% at depth four, and 24.37 / 29.15 /
29.53% at depth six. Unmerged sources obtain 97.88 +/- 0.18% task mean and
90.44 +/- 1.30% joint accuracy with the same training-only BN reset.

Both new variants satisfy the theorem through group-closed coordinate
partitions and their induced permutation action, with exact average/copy
maps and orbit-compatible normalization. Regular-only permits size-four
orbits; mixed allows sizes one/two/four. They share the same standardized
reconstruction objective and have no old alpha/beta penalty. Thus the main
comparison changes the greedy rule as well as its allowed representation;
it is not an isolated test of a symmetry mask on official ZipIt.

Maximum output invariance MSE is 2.67e-12 and hidden equivariance relative RMS
is below 8.50e-7. All 20 deeper checkpoints passed strict reload. Aggregate
accuracies are close to scalar at shallow depth, and regular reconstruction
has higher means at deeper sharing, but neither statistical equivalence nor
general superiority is established. The pair used to develop the new rule
is included. Large performance losses remain relative to the source models,
and expanded filters do not establish native storage savings.

Artifacts: `results/stage1/disjoint_c4/orbit_depths/{report.md,summary.json}`,
`pair_<id>/`, plus shallow `orbit_replication/` and `weak_pair_orbits/`.
The report now separates current results from historical protocols:
[main-text LaTeX](../overleaf/equivariant_merging_progress.tex),
[compiled PDF](../overleaf/main.pdf). The next validation proposal is in
[the research plan](research-plan.md); no new runs are launched.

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

## Original exploratory pair

Completed training array `28821419` and comparison job `28821625` (2m09s).
One independently trained pair: source A seed 0 on digits 0–4; source B seed
10000 on digits 5–9. Quarter-width C4 tutorial CNN, 31 training epochs,
fixed 55k/5k development split, best checkpoint selected by validation CE.
All reported results are validation results over all four C4 rotations.

Sources selected before merge recalibration: A 99.68%, B 96.64%.
With the same training-only BN reset used for the merges: A 99.64%, B 96.28%,
task mean 97.96%, joint accuracy 88.64%.

## Matched hyperparameter comparison

All rows below use alpha=0.3, beta=1.0 and identical calibration data.
Task-specific suffixes and original readouts remain after each shared prefix.

| Shared convolutions | Official scalar-matcher ZipIt | Phase-blind fields | Group-aware ZipIt |
|---|---:|---:|---:|
| 2/6 | 89.37% | 74.10% | 91.12% |
| 4/6 | 69.25% | 59.26% | 64.10% |
| 6/6 | 45.16% | 37.02% | 41.46% |

These are means of task-aware accuracies. At two shared convolutions, the
group-aware model has A 94.12%, B 88.12%, joint 73.82%; the scalar model has
A 88.68%, B 90.05%, joint 71.00%. Thus the group-aware mean improves by
1.76 percentage points, with a gain on A and a loss on B. Its probability
invariance MSE is 1.08e-12, versus 4.49e-2 for the scalar control.

At beta=0.125, group-aware task means are 68.62%, 67.70%, 42.42% for
depths 2, 4, 6; official scalar means are 66.79%, 59.93%, 41.43%. These
are additional validation conditions, not independent replications. Neither
method retains the specialist performance when the entire backbone is shared.

## Correctness and limitations

The official scalar matcher is loaded unchanged from pinned revision
`1b6ca40ba7fa6203b3bb5511d404f756d3274372`; its Conv and BN handlers pass
conformance checks. The graph adapter is ours. Group-aware matching retains
the existing custom greedy rules; custom-scalar and same-matcher no-phase
controls expose these differences. No gradient-based retraining is used.

All 24 official automatic duplicate reconstruction fixtures passed; known
copy transport, source exports, structured-map intertwining, save/reload and
BN learned-parameter checks passed separately. Original source scores and
recalibrated controls are both retained. Calibration uses 1,024 balanced
training images; BN reset uses 4,096, with no validation/test overlap.

Candidates store persistent expanded tensor filters. Two shared convolutions
still retain two four-convolution suffixes, so this is partial merging.
Dense export storage must be compared separately with the compact native
steerable coefficients; sharing does not by itself establish native storage
savings. No latency advantage is claimed.

## Reproduce and inspect

Configuration: [`stage1_disjoint_c4.json`](../configs/mnist/stage1_disjoint_c4.json).
Runner: [`task_study.py`](../experiments/mnist/task_study.py).
Raw report/CSV/JSON: `results/stage1/disjoint_c4/merging/`. Per-candidate
predictions, maps and checkpoints are retained in `pair_0/`; source hashes,
actual initialization seeds and implementation hashes are recorded.

```bash
python -m experiments.mnist.task_study train --task a --device cuda
python -m experiments.mnist.task_study train --task b --device cuda
python -m experiments.mnist.task_study merge --device cuda
```

The source commands retain completed runs. Changed implementations/protocols
require a fresh merge output directory. See the jobs README for submissions.

## Five-pair replication provenance

The user requested five total non-overlapping source pairs, adding eight models.
The original pair and its results remain intact. New pairs are (1, 10001),
(2, 10002), (3, 10003), and (4, 10004), with A/B seeds listed in that order.
The recipe, split, calibration samples, both betas and all depths are unchanged.
The new config is
[`stage1_disjoint_c4_5pairs.json`](../configs/mnist/stage1_disjoint_c4_5pairs.json).

Jobs: training array `28822816` (eight new models, up to four simultaneously),
merge array `28822946` (four comparisons after successful training), summary
`28822951` (CPU-only, after successful merging). Per-pair results are saved in
`results/stage1/disjoint_c4/merging_5pairs/pair_runs/`; the combined `report.md`,
`summary.csv`, `summary.json`, raw combined `results.csv`/`results.json`, and
`paired_differences.json` are saved in `merging_5pairs/`.

Report mean and sample SD across independent source pairs, with paired
within-pair advantages over the scalar and no-phase controls. The four new
pairs are also summarized separately because pair zero motivated replication.
No configurations are retuned and no test data are used. Checkpoint hashes
ensure sources are not reused between pairs. The completed replication and its updated interpretation are reported at the
top of this document.

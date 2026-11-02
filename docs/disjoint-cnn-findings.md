# Separate-task small-CNN findings — 2026-11-02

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

## Five-pair replication launched

The user requested five total non-overlapping source pairs, adding eight models.
The original pair and its results remain intact. New pairs are (1, 10001),
(2, 10002), (3, 10003), and (4, 10004), with A/B seeds listed in that order.
The recipe, split, calibration samples, both betas and all depths are unchanged.
The new config is
[`stage1_disjoint_c4_5pairs.json`](../configs/mnist/stage1_disjoint_c4_5pairs.json).

Jobs: training array `28822816` (eight new models, up to four simultaneously),
merge array `28822946` (four comparisons after successful training), summary
`28822951` (CPU-only, after successful merging). New per-pair results go to
`results/stage1/disjoint_c4/merging_5pairs/pair_runs/`; the combined `report.md`,
`summary.csv`, `summary.json`, raw combined `results.csv`/`results.json`, and
`paired_differences.json` will be written in `merging_5pairs/`.

Report mean and sample SD across independent source pairs, with paired
within-pair advantages over the scalar and no-phase controls. The four new
pairs are also summarized separately because pair zero motivated replication.
No configurations are retuned and no test data are used. Checkpoint hashes
ensure sources are not reused between pairs. Conclusions above remain those
of the original pair until the new runs finish.

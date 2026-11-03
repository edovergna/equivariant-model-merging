# Fashion-MNIST: frozen cross-dataset validation

Requested 2026-11-03. This changes the dataset while retaining the small C4
CNN and merging rules developed on MNIST. It does not validate another
architecture or group. Quarter-turn augmentation is our constructed benchmark.

## Completed results — 2026-11-03

All ten source trainings, five comparison tasks and CPU summary completed
successfully. The frozen rules were evaluated without retuning or gradient
fitting. Task-aware validation accuracy, mean +/- sample SD over five pairs:

| Shared convolutions | Official scalar (beta=1) | Regular reconstruction | Mixed-orbit reconstruction |
|---|---:|---:|---:|
| 2/6 | 64.92 +/- 8.70% | 67.13 +/- 4.35% | 69.15 +/- 6.00% |
| 4/6 | 48.15 +/- 5.33% | 47.98 +/- 7.48% | 46.60 +/- 6.09% |
| 6/6 | 37.30 +/- 6.56% | 35.74 +/- 6.48% | 34.89 +/- 6.78% |

After the common training-only BN reset, unmerged sources obtain task A
91.33%, B 96.18%, task mean 93.76 +/- 0.28%, and joint 75.44 +/- 1.20%.
Before reset their task mean is 94.33 +/- 0.36%. At depth two, scalar task
A/B accuracies are 59.01/70.84%, regular reconstruction 63.87/70.39%, and
mixed reconstruction 63.49/74.81%. Joint accuracies are 44.05 +/- 9.86%,
44.21 +/- 6.24%, and 47.27 +/- 5.92%, respectively.

The mixed shallow mean exceeds scalar by 4.23 points, but it wins in only
2/5 pairs; paired differences are +13.98, +20.01, -8.20, -4.06, -0.61 points.
Regular reconstruction averages +2.21 points with 3/5 wins. These results
support useful equivariant partial merging on new data, not a consistent
seed-wise advantage or statistical equivalence. The deeper MNIST advantage
does not transfer: both reconstruction variants are below scalar at full
sharing and all methods lose substantial source performance.

The old phase-aware whole-field means at 2/4/6 shared layers are
63.28/45.72/37.03%; phase-blind fields give 60.42/39.79/31.49%.
Both reconstruction variants retain output invariance MSE below 4.60e-12
and hidden equivariance relative RMS below 9.47e-7. Scalar output invariance
MSE reaches 0.23/0.33/0.45 across depths. Every reconstruction model physically
shares its listed prefix and passed strict reload. Expanded-storage caveats
still apply.

All **120/120** official automatic duplicate fixtures passed on the trained
sources, resolving the failed tiny-smoke checks for this experiment.
The summary contains 185 rows. Fifty main result rows (15 scalar, 30
reconstruction, five unmerged controls) were independently recomputed from
saved predictions; aggregate means/sample SDs were checked separately.
Receipt: `summary/verification.json`. The main table is
`results/stage1/fashion_c4/summary/comparison.md`. No new jobs are launched
as part of this results check. Held-out test performance remains unevaluated.

## Inference FLOPs and latency

Accuracy loss and the cost of deeper sharing should be judged against the
scalar control at the same compute budget. These are standard merging
trade-offs; they do not by themselves establish a failure specific to the
equivariant method. ZipIt motivates partial merging because features become
less correlated in later layers: [paper, Section 1](https://arxiv.org/abs/2305.03053).

Measured on loaded pair-0 checkpoints, with predictions checked against saved
outputs. Scalar, regular and mixed merges have identical convolution/matmul
counts at each depth. These counts do not depend on learned weights or orbit
ordering; the GPU job repeats the measurement on every pair.

| Shared convolutions | Both task outputs, MFLOPs/image | Reduction versus both sources |
|---|---:|---:|
| Unmerged pair | 253.5646 | 0.00% |
| 2/6 | 215.6890 | 14.94% |
| 4/6 | 157.0474 | 38.06% |
| 6/6 | 126.7882 | 50.00% |

For a **known task with only its suffix/head executed**, every merged depth
and its original single-specialist baseline takes **126.7823 MFLOPs/image**.
There is no arithmetic reduction for that workload at the current widths.
This distinction matters when interpreting speed benefits. Native steerable
and exported source implementations also have equal convolution FLOPs despite
different parameter storage.

Convention: multiply-add is two FLOPs; learned and fixed antialiased
convolutions plus linear layers are counted. BN, activations, maxima, masking,
indexing and copies are excluded from this arithmetic counter. GPU latency
includes those operations, using already resident FP32 inputs, TF32 disabled,
eager execution, ten warmups, 50 forwards per round and three rounds. CUDA
events and synchronized wall times are retained. Batch sizes are 1 and 64;
all five pairs compare native and exported unmerged sources, scalar ZipIt,
and regular/mixed reconstruction at depths 2/4/6. Candidate order is shuffled
reproducibly within each pair. Known-task routes are checked against the
corresponding joint-output slices. No fitting or BN reset is performed.

CPU counts: `results/stage1/fashion_c4/inference_cost/flops_pair0/`.
GPU timing job **28854845** was submitted from frozen code commit `9e3bbe1`.
Outputs use `inference_cost/gpu_28854845/`; that benchmark completed.
For both outputs at batch 64, native and exported unmerged pairs take
5.201/2.194 ms, depth-two scalar 1.877 ms, regular 2.662 ms and mixed
2.966 ms. Mixed is 1.75x faster than native but 35.2% slower than the
equivalent exported pair. Lower convolution FLOPs have not produced a
shallow-merge speedup beyond export in this implementation. The cost command is part of the existing
task runner, with shared counting/timing helpers in `common/runtime.py`.

## Frozen protocol

- Fashion-MNIST's 60,000 training images use the same fixed stratified
  55,000/5,000 training/validation split policy (seed 20261001). No held-out
  test images are evaluated. Archives come from the authors' HTTPS GitHub
  mirror and pass torchvision's official MD5 checks.
- Task A: IDs 0–4 (T-shirt/top, trouser, pullover, dress, coat).
  Task B: IDs 5–9 (sandal, shirt, sneaker, bag, ankle boot).
  Each task has its original five-class head and ID-offset label convention.
- Five independent pairs: A seeds 0–4; B seeds 10000–10004. All ten models
  train from scratch on Fashion-MNIST without a shared parent checkpoint.
- Same quarter-width six-convolution C4 CNN, 31 epochs, Adam learning rate
  5e-5, weight decay 1e-5, batch size 64 and exact quarter-turn augmentation.
  Pad to 29x29 before rotation; inputs stay in [0,1]. Best source checkpoint
  uses validation cross-entropy. Inspect convergence before interpreting
  merge quality; this launch does not retune the source recipe.
- Official scalar, custom-scalar audit, phase-blind fields and old phase-aware
  whole-field rules retain alpha=0.3 and betas 0.125/1.0. Beta=1 is the primary
  scalar comparison; beta=0.125 is a prespecified secondary condition.
- Regular-only and mixed-orbit reconstruction retain the frozen standardized
  Ward objective, exact average/copy maps and orbit-compatible normalization.
  They have no old alpha/beta penalty. Scalar Ward and sequentially refitted
  maps are not added to this run.
- Every pair compares 2/4/6 physically shared convolutions, halving each
  concatenated interface's scalar width. Reconstruction maps are fitted once
  through layer six and all depths use the same map prefixes. Original task
  suffixes/readouts remain as appropriate.
- Matching uses 1,024 task-balanced training images; forward-only BN reset
  uses 4,096. Reconstruction reuses each baseline's exact activation moments,
  calibration IDs and checkpoint hashes. No gradient-based merge fitting.
- Report both tasks, task-aware mean, joint accuracy under the fixed per-head
  softmax convention, hidden equivariance, output invariance and resource
  counts. Mean/sample SD and paired differences are across five source pairs.
  Expanded filters do not establish native storage or latency savings.

## Implementation and checks

Config: `configs/mnist/stage1_fashion_c4_5pairs.json`. Its only difference
from the MNIST five-pair config is `training.dataset="fashion_mnist"`.
The existing data module, task runner, orbit module and Slurm script are
extended; no single-use Python runner is added. Missing dataset selection
still means MNIST. Test-set dispatch also respects checkpoint dataset identity.

Pre-submission checks include task/orbit regressions and a small real
Fashion-MNIST source-training/merge/reconstruction/report smoke. The smoke
checks execution, not accuracy or convergence. Official automatic duplicate
recovery remains a separately recorded diagnostic; explicit transport passing
does not turn an automatic-recovery failure into a pass.

Completed preflight: 9 task tests, 7 orbit/report tests, and the legacy MNIST
split regression passed. Matching-function ASTs are unchanged. The actual
one-epoch/200-training-image smoke produced 31 baseline rows and six shared
reconstruction models, all passing strict reload; maximum reconstruction
invariance MSE was 1.11e-13. The automatic duplicate diagnostic passed 20/24
fixtures. Failures occur in source B at layers four/six, with 6/22 inactive
coordinates respectively; inactivity alone is not a proven cause. This smoke
does not validate the official baseline's automatic recovery. Full-source
audits are rerun and failures are surfaced in the joined report. Logs:
`/tmp/equi-fashion-{task-tests,orbit-tests,legacy-data,smoke}.log`; smoke
artifacts: `results/stage1/fashion_c4_smoke/`.

## Jobs and artifacts

Use `jobs/stage1_disjoint_c4.sh`,
`TASK_STUDY_CONFIG=configs/mnist/stage1_fashion_c4_5pairs.json` and
`STAGE1_TASK_ROOT=results/stage1/fashion_c4`:

1. `train-all-pairs`: array 0–9, maximum four concurrent A100s, 20-minute
   limits. Index `2*r` trains A/r; `2*r+1` trains B/(10000+r).
2. `compare-all-pairs`: array 0–4 after all sources succeed, maximum four
   concurrent A100s, 20-minute limits. Each task runs old baselines and both
   frozen reconstruction variants at all three depths.
3. `summarize-all-pairs`: CPU job after all comparisons succeed. Source,
   calibration, protocol and candidate coverage are checked before joining.

Job IDs and frozen hashes: `results/stage1/fashion_c4/submission.json`.
Submitted jobs: training array **28853006**, comparison array **28853008**
(after successful training), CPU summary **28853009** (after comparisons).
Code was frozen at commit `5300548` before submission. No running-job
monitoring is performed after launch.
Outputs: `sources/`, `merging/pair_<id>/`, `reconstruction/pair_<id>/`, and
`summary/` under that root. The primary table is `summary/comparison.md`;
machine-readable summaries and paired differences are `summary/comparison.json`.
No polling is needed while this queued pipeline runs.

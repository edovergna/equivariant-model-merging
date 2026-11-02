# Fashion-MNIST: frozen cross-dataset validation

Requested 2026-11-03. This changes the dataset while retaining the small C4
CNN and merging rules developed on MNIST. It does not validate another
architecture or group. Quarter-turn augmentation is our constructed benchmark.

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

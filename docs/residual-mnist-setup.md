# Residual CNN: MNIST and Fashion-MNIST

Current follow-up: five-pair replication completed after the
pilot and merge controls. Reuse pair 0, train sixteen missing specialists on
the unchanged recipe (pairs 1–4 on each dataset), then repeat the frozen
scalar/mixed/regular comparison. Integration/training/merge arrays:
**28927320 / 28927321 / 28927322**, tag `20261105T165418Z`, at most two GPUs.
All runs completed with exit code zero. Output-matched regular full-fit block
task means across five pairs are 73.96% MNIST / 66.04% Fashion; scalar
62.44% / 52.43%, with symmetry retained by the structured construction.
See [the replication protocol](https://github.com/edovergna/equivariant-model-merging/blob/3e567368ce7f4963819d73402b7c4276c94cbd4d/docs/residual-first-merge.md#five-pair-replication).
The sections below record the original pilot setup and results.

Prepared 2026-11-05 without submission, then **pilot launch authorized and
submitted** that day. GPU checks 28920043 gate real-epoch timing 28920045;
CPU release 28920047 reads both timing receipts and queues four specialists:
A seed 0 and B seed 10000 on each dataset, 31 epochs each, at most two GPUs.
At the pilot submission, the five-pair sweep was unsubmitted and no real source was
trained yet. CPU setup checks use synthetic images and a single optimizer
step, then inspect the cached training data. The GPU job file itself never
submits follow-ups.

Submission commands, frozen-input hashes and the release script are recorded
in `results/stage2/residual_launch_20261105T115826Z/`. The release writes
`pilot_submission.json` with the actual training job ID. Wall time is
1.35 times the slowest measured 31-epoch estimate plus ten minutes, rounded
up to minutes with a twenty-minute minimum; estimates above twelve hours
stop release for inspection. Success dependencies and invalid-dependency
cancellation gate every stage. Slurm accepted the jobs with a low-budget
warning; insufficient budget can still cancel them.

## Pilot results — completed

GPU checks, timing and automatic release completed successfully. Pilot array
**28920274**, tasks 0–3, completed all 31 epochs with exit code zero. No jobs
remained running or pending at the pilot-results check. Replication was later
submitted as recorded above.

| Dataset | A (classes 0–4), seed 0 | B (classes 5–9), seed 10000 | Task-aware mean | Selected epochs A/B |
|---|---:|---:|---:|---:|
| MNIST | 99.60% | 96.32% | 97.96% | 31 / 30 |
| Fashion-MNIST | 92.60% | 97.00% | 94.80% | 28 / 31 |

These are own-task validation accuracies on 2,500 examples per task, averaged
over the four exact C4 actions. Selection minimizes validation cross entropy,
not classification error: Fashion A's final epoch scores 92.76%, but its
selected epoch 28 has lower cross entropy and scores 92.60%. The task-aware
mean is an unmerged specialist-pair reference, not a merged-model or joint
10-class score. Each specialist has only its own five-class head.

Slurm elapsed times A/B were 4:46 / 4:46 on MNIST and 4:36 / 4:41 on Fashion.
One-epoch timing measured about eight seconds including four-action validation.
All pilot setup/timing/training jobs together used approximately 45.31 billing
units from Slurm allocated billing rates times elapsed hours; this is an
accounting estimate, not an invoice.

GPU synthetic checks passed all interfaces and strict reload: maximum hidden
relative RMS 1.13e-6. Selected trained checkpoints have probability-invariance
mean squared error between 6.78e-14 and 1.04e-12 on their full validation sets;
these are output diagnostics, not trained hidden-feature measurements.

The curves show useful sources and flattening accuracy. Cross entropy still
improves near epoch 31 for several specialists, so this does not establish
full optimizer convergence. Keep the frozen pilot recipe for the first merge
diagnostic; no automatic training extension or replication is released.
The next experiment uses the now-implemented residual-graph adapter below,
validated with uncompressed/duplicate controls before sharing the stem plus
one complete identity block. See the [first merge design](https://github.com/edovergna/equivariant-model-merging/blob/3e567368ce7f4963819d73402b7c4276c94cbd4d/docs/residual-first-merge.md). Compare official scalar ZipIt, equal-mean equivariant maps
and half/full fits with both task heads retained.

All four best checkpoints strictly reload into fresh native residual models;
metadata and selection match their histories. A separate eight-example per-task
CPU probe passes all four C4 actions (max logit difference 1.29e-5). This is a
reload/symmetry check; the full validation accuracies above come from training
receipts and were not independently recomputed.

Machine-readable results and checkpoint consistency checks are saved to
`results/stage2/residual_launch_20261105T115826Z/pilot_results.json`.
The launch description below is retained as the submission-time record.

## Architecture and provenance

Use the preactivation `WideBasic` block from the pinned escnn
`examples/e2wrn.py`, commit `9ad44cc37d694d9c805c4fef4d16722a254b3bf2`.
The upstream file was fetched and its SHA-256 verified against the previously
recorded `9cbab6b8dda13c4d150f8bda6dee1ee3a0fc2c0beeea6928ae6550f36874bd88`.
The extracted/adapted block and changes are under `third_party/escnn/`.
This is an author-block adaptation, not an exact published WRN reproduction.
The previous RGB/CIFAR WRN plan remains separate and unexecuted.

| Location | Choice | Reason |
|---|---|---|
| Symmetry | C4 throughout the backbone | Extend a validated group while adding residual connections; keep one action throughout |
| Input | One channel, existing 28-to-29 padding and circular mask | Preserve the previous grayscale preprocessing and rotation center |
| Stem | 5x5 lifting convolution, six regular fields | Author WRN stem kernel; 24 scalar channels match the small-CNN starting width |
| Backbone | Three stages, two preactivation blocks per stage | Six residual blocks provide four identity skips and two projection skips |
| Widths | 6/12/24 regular fields = 24/48/96 scalar channels | Modest growing width without a large WRN benchmark or a width search |
| Residual branch | BN-ReLU-3x3 Conv-BN-ReLU-3x3 Conv | Preserve the author's preactivation ordering |
| Downsampling | First block of stages 2 and 3, stride two in branch's second Conv and shortcut | Author transition structure; tested 29 -> 15 -> 8 lattice alignment |
| Identity shortcut | Raw input x | Preserve the author's identity path |
| Projection shortcut | 1x1 Conv on BN-ReLU(x), shared with branch preactivation | Preserve the author's projection path; it is not a projection of raw x |
| Field types | All regular until readout | Avoid adding the author's final regular-to-trivial transition at the same time |
| Normalization | InnerBatchNorm, momentum .1, affine/stats tied across each regular field | Same normalization family and momentum as the validated small CNN; no LayerNorm adapter |
| Dropout | Zero (module omitted) | Existing baseline uses no dropout; avoid another stochastic component |
| Readout | Final BN/ReLU, mean over group and spatial sites, linear five-class head | Simple invariant linear pooling; avoid a nonlinear pooling-boundary approximation |
| Parameters | **87,287 per specialist** | Measured from the prepared default architecture, not a width-matching claim |

The six blocks have spatial sizes 29,29,15,15,8,8. All convolutions are
bias-free, with the author's basis cutoff `3*r`; the task head has a bias.
ReLU and residual addition are out-of-place to keep activation hooks safe.
`recompute=True` gives separate basis buffers to independently built models.
The final BN uses .1 rather than the full upstream WRN's .9. The invariant
mean readout replaces its final trivial-field stage and global-average head.
These are explicit adaptations, not claims that residuals are the only change
from our earlier sequential CNN.

## Data, seeds and optimizer

The two configs differ only in dataset identity. The architecture, merging
plan and all other training settings are identical.

| Choice | Setting | Reason |
|---|---|---|
| Tasks | Class IDs 0–4 / 5–9; labels local to each five-class head | Same separate-task setting as the completed merges |
| Split | Existing stratified 55k training / 5k validation, seed 20261001 | Same split protocol and no test-set selection |
| Augmentation | Uniform exact quarter-turn after padding | Preserve C4 benchmark semantics and avoid interpolation |
| Pilot | A seed 0, B seed 10000 on each dataset | Check convergence/runtime before committing to replication |
| Replication | A seeds 0–4, B seeds 10000–10004, five independent pairs per dataset | Same five-pair protocol; reuse pilot checkpoints |
| Optimizer | Adam, learning rate 5e-5, weight decay 1e-5 | Start from the validated MNIST recipe; do not import a CIFAR SGD schedule |
| Budget | 31 epochs, batch size 64 | Hold the first source recipe fixed and assess learning curves |
| Selection | Lowest own-task validation cross entropy over four rotations | Same specialist checkpoint policy as before |
| Precision | FP32; TF32 disabled in the residual runner | Predictable symmetry diagnostics |

Cached data counts are MNIST A/B 28,096/26,904 training examples and
2,500/2,500 validation; Fashion A/B 27,500/27,500 training and 2,500/2,500
validation. Dataset split/indices are saved separately per source root.

The five-pair sweep is prepared, not automatically released. First run GPU
correctness checks and timing, then inspect the one-pair-per-dataset learning
curves. The copied optimizer/epoch count is a starting recipe, not evidence
that residual specialists have converged. Poor source convergence must be
addressed before interpreting merging losses; any recipe revision is frozen
before the remaining pairs are trained.

## Residual merge protocol (first stem/block1 adapter implemented)

The existing sequential-CNN merger assumes six serial convolution blocks and
cannot be applied to these checkpoints. The separate adapter in
`experiments/mnist/residual_merging.py` now supports a shared stem and a
shared stem plus the first identity block. Deeper stage and projection
compression remain specified future work. See the [first merge protocol](https://github.com/edovergna/equivariant-model-merging/blob/3e567368ce7f4963819d73402b7c4276c94cbd4d/docs/residual-first-merge.md).

Compare the official scalar ZipIt matcher with a residual-graph adapter,
equivariant equal-mean maps, and the same half/full anchored fits. Keep
alpha=.3/beta=1 for the scalar baseline; group-closed mixed Ward provides
the structured partition; fitting keeps relative ridge 1e-4, strengths .5/1,
1,024 balanced training calibration images and the 4,096-image BN reset.
The half-width target is relative to concatenated source scalar width.
No task-head fitting or gradient retraining is planned.

Use one residual-stream map per identity-connected stage:

- Stage 1: stem output, block 1 output and block 2 output share a map.
- Stage 2: block 3 output and block 4 output share a map.
- Stage 3: block 5 output and block 6 output share a map.
- The hidden interface after each branch's second ReLU can have its own map.

Both paths must land in the same coordinates before addition. An identity
source skip is transported as M_out U_in; keeping an identity implementation
requires this to equal I. Tied exact mean/pseudoinverse maps ensure that.
The scalar baseline's epsilon coefficients must be respected: use its actual
transported skip, rather than asserting its M U is exactly I.
Projection-shortcut convolution weights use M_out W_skip U_in **at the
preactivated input to that convolution**. The shared BN/ReLU before the main
and projection branches must also be handled; the whole shortcut is not
merely a linear map on the raw residual stream.

First share the stem plus one complete identity residual block. Then test the
first stage and later stage boundaries separately. This tests an actual shared
residual computation. Keep both original task heads. Evaluate each specialist
on its supported task, the unmerged pair and all merged candidates through
per-task A/B, task-aware mean, official-normalized joint accuracy, reconstruction,
hidden/output symmetry and resource counts. An absent specialist task head
does not define meaningful cross-task accuracy by itself.

## Executable preparation and validation

- Model/runner: `experiments/mnist/residual.py`.
- Author block/provenance: `third_party/escnn/residual_block.py` and
  `residual_provenance.json`.
- Configs: `configs/mnist/stage2_residual_{mnist,fashion_mnist}_c4.json`.
- Prepared job: `jobs/stage2_residual_mnist.sh`; defaults to **check**, not train.
- Source roots: `results/stage2/residual_<dataset>_c4/sources/`.

Available stages (only the pilot pipeline submitted):

| Stage | Array indices | Work |
|---|---|---|
| check | 0–1 | One dataset per index; synthetic forward/backward, all C4 interfaces and reload checks |
| time | 0–1 | One real epoch per task on each dataset; estimate runtime including four-action validation |
| train-pilot | 0–3 | One checkpoint per index: two datasets x two tasks, pair zero only |
| train | 0–19, at most four GPUs recommended | One checkpoint per index: two datasets x five pairs x two tasks |

The GPU script does not invoke `sbatch`. The separately submitted CPU release
artifact queues only the four pilot sources after checks/timing succeed and
verifies that launch input hashes are unchanged. It never releases the full
sweep. Training configs, architecture and source-code hashes are recorded
together to prevent mixing checkpoint architectures on resume.
Timing is pending at submission, so full wall time and allocation cost remain
unmeasured. Checks and timing retain their prepared twenty-minute limits;
the release calculates the training limit using the margin described above.
A one-epoch estimate excludes initialization/checkpoint overhead.

CPU full-width checks passed on both dataset configurations. All 13 captured
interfaces (stem, six branch-hidden and six residual outputs) pass C4 checks;
maximum hidden relative RMS is 1.28e-6 and max logit difference 8.95e-8 on the
synthetic probe. Zero-branch tests distinguish identity from preactivated
projection correctly. Synthetic backward/optimizer update, train/eval cache
transitions and strict native checkpoint reload passed. The shared endpoint
trainer was exercised on a tiny synthetic fixture and saves residual-model
weights/metadata correctly. These are execution checks, not source accuracies.
These CPU checks preceded launch; actual GPU checks and pilot training have
since completed as recorded above. Full optimizer convergence remains unproven.

Receipts: `results/stage2/residual_setup_20261105/{mnist,fashion_mnist}/checks.json`.

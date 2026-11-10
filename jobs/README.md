# Jobs for the staged study

New-account setup: `00_setup_environment.sh` rebuilds the environment on CPU
with `requirements-cluster.txt` pins and runs the relevant test suites.
Follow it with CIFAR `check` on A100 using `afterok`; neither trains sources.
See [exact setup submissions](../docs/cluster-migration.md#job-only-environment-setup).


Current reconstruction ablations: `reconstruction_fit.sh` runs only existing
specialists; source training is not part of this dispatcher. Historical
wrappers 01–14 moved to `jobs/legacy/`. Migration packing uses `migration.sh`
and the verified standard-library utility `scripts/migrate_workspace.py`.
See [transfer instructions](../docs/cluster-migration.md).


## Residual MNIST/Fashion — first merge completed

`stage2_residual_mnist.sh` defaults to synthetic/data checks for both datasets
(array 0–1). `RESIDUAL_STAGE=time` uses the same dataset indices; pilot training
uses array 0–3 (one task per job), and full training supports array 0–19.
Pilot array 28920274 completed all four 31-epoch sources: task-aware means
97.96% MNIST / 94.80% Fashion. Each task took 4:36–4:46. Pilot merging
and five-pair replication completed, as recorded below.

The GPU script itself does not submit follow-ups. On 2026-11-05, checks
28920043 and timing 28920045 were submitted with success dependencies. CPU
release 28920047 reads both timing receipts and queues pilot array 0–3%2 with
a wall limit of 1.35 times the slowest full-run estimate plus ten minutes
(minimum twenty minutes; stop above twelve hours). The reproducible release
script and submission receipts live under
`results/stage2/residual_launch_20261105T115826Z/`; the actual training job ID
is recorded in `pilot_submission.json`. `RESIDUAL_RUN_TAG` selects stable
check/timing output names. Pilot convergence was inspected before releasing
replication. Slurm warned that the budget is low. [Choices, scope and validation](../docs/residual-mnist-setup.md).

The same script now accepts `RESIDUAL_STAGE=check-merge` and `merge`, array
0–1 (MNIST/Fashion). Gate the full `merge` array on successful integration
checks, with `--kill-on-invalid-dep=yes`; set a fresh `RESIDUAL_RUN_TAG` for
stable output paths. Submitted 2026-11-05: check array 28921323, comparison
array 28921324, tag `20261105T130402Z`; both completed successfully. Each full job compares both boundaries (stem; stem plus
first block), four match/map methods and two unmerged references. No source
training is performed. [First residual merge protocol](../docs/residual-first-merge.md).

`RESIDUAL_STAGE=check-location` and `merge-location` run the controlled
input/output stream-matching comparison, with the complete official graph
audit as a gate. Set `RESIDUAL_REFERENCE_TAG=20261105T130402Z` and a fresh
`RESIDUAL_RUN_TAG`; array 0–1 is MNIST/Fashion. Full jobs reproduce the saved
input controls and evaluate output matching with every branch-hidden map
frozen from that reference. Keep an after-success dependency from both
integration tasks to both full tasks, with invalid-dependency cancellation.
Completed arrays: check 28924135, full 28924137; tag `20261105T145341Z`.
Both input-control reproductions and frozen-hidden-map/statistics checks pass.
No source training is performed. Nested `input/` and `output/` results and a
combined report are written under the stage's dataset-specific output root.

`RESIDUAL_STAGE=check-regular` and `merge-regular` compare mixed output
actions with the original canonical regular representation. Set
`RESIDUAL_REFERENCE_TAG=20261105T145341Z` to reuse the completed location
comparison's cached statistics and a fresh `RESIDUAL_RUN_TAG`. Array 0–1
is MNIST/Fashion. Both locations, both sharing boundaries and equal/half/full
fits are compared; regular outputs are enforced at both interfaces. GPU
integration must succeed before full comparison submission can start.
Cached mixed results are joined, and scalar/source prediction controls are
reproduced. Submitted check/full arrays **28925978/28925980**, tag
`20261105T155155Z`; both completed. No source training is performed.

For five-pair replication, `RESIDUAL_STAGE=train` uses indices 0–19:
dataset=index/10, replicate=(index%10)/2, task A/B by even/odd index.
Only missing sources are submitted: indices 2–9 and 12–19, since pair 0
already exists. Training remains 31 epochs with the unchanged source configs.
`RESIDUAL_STAGE=merge-pairs` uses indices 0–9: dataset=index/5 and
replicate=index%5. Submit only 1–4 and 6–9, after successful new training.
Each task repeats the full pilot sequence: initial mixed input match,
controlled input/output location comparison, then regular/mixed comparison
with identical cached moments. Both boundaries, scalar controls, equal/half/full
and full correctness gates remain fixed. Results are under
`merge-pairs_<tag>/seed_<replicate>/`; the top-level `results.json` has 32 rows
with artifact paths and replicate identity. Pair 0 is reused from
`merge-regular_20261105T155155Z/`. These are five prescribed seed pairs per
dataset (A=r, B=10000+r), rather than all cross-products of sources.
Submitted 2026-11-05, tag `20261105T165418Z`: integration **28927320** gates
training **28927321** (sixteen new sources), which gates comparisons
**28927322** (eight new pairs). All stages allow at most two A100s, with
success dependencies and invalid-dependency cancellation. Fifteen CPU tests,
shell syntax and source-protocol compatibility pass. Slurm accepted all three
arrays with the existing low-budget warning. Receipt:
`results/stage2/residual_pairs_launch_20261105T165418Z/submission.json`.
All three arrays completed with exit code zero. Sixteen source runs took
4:30–5:02 each, eight comparisons 3:57–4:13 each. All 320 compared prediction
rows independently verify. Five-pair summaries, full tables and verification
are saved as `summary.json`, `report.md`, `verification.json` beside the receipt.
No new jobs submitted during the 2026-11-06 check.

## Residual depth curve through stage 1

`RESIDUAL_STAGE=check-depth` / `merge-depth` reuse the trained five pairs and
append a shared stem plus both first-stage identity blocks. Both source tails
lose those blocks, retaining four native blocks starting at the first projection.
Arrays use dataset=index/5, replicate=index%5: indices 0–9 cover all ten pairs.
Use check array 0,5 for the two datasets' pilot sources, and success-gate the
full 0–9%2 array on both checks with invalid-dependency cancellation.
Set a fresh `RESIDUAL_RUN_TAG` and `RESIDUAL_REFERENCE_TAG=20261105T165418Z`.
Pair 0 references its original `merge-regular_20261105T155155Z`; pairs 1–4
reference `merge-pairs_<reference-tag>/seed_<r>/regular`.

Each pair compares scalar, mixed and regular equal/half/full at both matching
locations. Output matching is after the second residual sum; both branch-hidden
maps stay frozen. The old input interfaces must reproduce exactly. Regular
outputs have six C4 fields at all three interfaces. Full runs write eighteen
new depth-two/control rows, then join fourteen non-control rows to the cached
32-row earlier comparison, yielding 46 depth-curve rows per pair. Gates use
small subsets and write fourteen execution rows; those accuracies are not
performance estimates. Seventeen CPU tests pass; no source training is needed.
Trained-MNIST CPU integration passes both sites. Submitted 2026-11-06:
GPU checks **28939294** (0,5), full comparisons **28939295** (0–9), with
success dependency and invalid-dependency cancellation. Tag `20261106T093708Z`;
at most two A100s per active stage, twenty-minute limits. Receipt:
`results/stage2/residual_depth_launch_20261106T093708Z/submission.json`.
Slurm accepted both arrays with the existing low-budget warning.
Both gates and all ten comparisons completed successfully; full tasks took
2:12–2:26 each. All 180 new compared prediction rows verify; 320 cached rows
remain unchanged. Five-pair output-matched regular full-fit task means:
66.11% MNIST / 57.86% Fashion; joint 47.88% / 40.21%. Full depth tables,
grouped means/sample standard deviations and verification are saved as
`report.md`, `summary.json`, `verification.json` beside this depth receipt.
No source training or new jobs submitted during the results check.

## Fully shared residual backbone

`RESIDUAL_STAGE=check-full` / `merge-full` run the full-backbone comparison on
the trained source pairs. Indexing is dataset=index/5, replicate=index%5.
Use `RESIDUAL_REFERENCE_TAG=20261106T093708Z` for the completed two-block
depth experiment and a fresh `RESIDUAL_RUN_TAG`. References are
`merge-depth_<reference-tag>/seed_<r>/`. Gate the full 0–9%2 array on
successful pilot integration indices 0,5, with invalid-dependency cancellation.

All six blocks, both projections and final BN/ReLU/pool are shared once;
only two linear readouts remain. Stage widths retain 6/12/24 regular C4 fields
for regular variants. There are nine merge maps. Two locations and seven
scalar/mixed/regular variants produce fourteen new full-depth rows per pair.
Full runs append these to the previous 46-row depth curve (60 rows total),
with no duplicate source control entries. Uncompressed full-validation logits
are additionally checked against saved source predictions. Hidden matching
and duplicate recovery can be reused across locations after exact moment
equality; the three changing stream sites are rematched. No source training.
Twenty CPU tests pass before submission. Check-only scores are execution
checks rather than performance estimates; both task-aware and joint accuracy
are evaluated in the full jobs, with equivariance, head tying and FLOP checks.
Trained-MNIST CPU integration passes all fourteen constructions; hidden reuse
matches independent recomputation. Submitted 2026-11-06: integration
**28941339** (0,5), full **28941340** (0–9), tag `20261106T105402Z`;
success dependency and invalid-dependency cancellation, at most two A100s,
twenty-minute limits. Receipt:
`results/stage2/residual_full_launch_20261106T105402Z/submission.json`.
Slurm accepted both arrays with the existing low-budget warning. No training.
Both gates and all ten full jobs completed with exit code zero; full jobs
took 4:43–5:17. All 140 new prediction rows, twenty specialist table rows,
ten full-validation uncompressed controls, twenty source hashes and 540
regular interface maps independently verify. Four-row primary tables,
full-depth ablations and depth curves are in `report.md`, `summary.json`
and `verification.json` beside the full submission receipt. No new jobs
submitted or head refitting performed during this results check.

## Fitted-map transfer to existing C4 and spherical checkpoints

See [the frozen protocol](../docs/fitted-map-transfer.md). For C4, reuse stages
`fit-reconstruction` and `summarize-fitted` with the respective five-pair
config/root. Input resolution handles both generations of saved directories;
summary discovers the configured seed IDs automatically.

For the spherical runner, `SPHERICAL_MERGE_PHASE=fit-check` gates `task-fit`
array 0–1 (cross23/cross32). `task-fit-report` is a CPU stage after both.
`SPHERICAL_FIT_ROOT` selects the fresh output root. No sources are retrained.

## Fixed-action dense reconstruction maps

Use the existing D4 fifteen-pair config/root and stage `fit-reconstruction`.
Submit array task 0 as the integration gate, then array 1–14%4 after its
success. A CPU `summarize-fitted` stage depends on the second array.
Three depth-two models are evaluated per pair; no training is run.
See [the fixed design](../docs/fitted-equivariant-maps.md) and submission
receipt under `results/stage1/fashion_d4/fitted_maps/submission.json`.

## D4 scalar control and 15-pair confirmation

See [the fixed design](../docs/d4-confirmation.md). Set
`TASK_STUDY_CONFIG=configs/mnist/stage1_fashion_d4_15pairs.json`,
`STAGE1_TASK_ROOT=results/stage1/fashion_d4` and
`TASK_STUDY_SCALAR_WARD=1`. Submit `scalar-ward` (0–4%4), followed by CPU
`summarize-control` and source training `train-all-pairs` (10–29%4).
The latter feeds `compare-all-pairs` (5–14%4), then CPU `summarize-expanded`.
Pass after-success dependencies and `--kill-on-invalid-dep=yes`; use 30-minute
GPU and 10-minute CPU limits. Arrays never retrain old pairs 0–4. All five
job IDs are recorded in `results/stage1/fashion_d4/confirmation_submission.json`.

## D4 validation

Use the existing stages with
`TASK_STUDY_CONFIG=configs/mnist/stage1_fashion_d4_5pairs.json` and
`STAGE1_TASK_ROOT=results/stage1/fashion_d4`. Submit a single `smoke-group`
task first; gate the `train-all-pairs` array (0–9%4) on its success, then
`compare-all-pairs` (0–4%4), `summarize-all-pairs` (one CPU task), and
`benchmark` (one A100 task). Pass `--kill-on-invalid-dep=yes` downstream.
Use 30-minute GPU and 10-minute summary limits. See
[the D4 protocol](../docs/fashion-d4.md); accepted IDs are recorded in
`results/stage1/fashion_d4/submission.json`.

## Fashion-MNIST frozen validation

For saved-checkpoint FLOPs and measured A100 latency (no training):

```bash
sbatch --array=0 --time=00:20:00 --job-name=equi-fashion-cost \
  --export=ALL,TASK_STUDY_STAGE=benchmark,TASK_STUDY_CONFIG=configs/mnist/stage1_fashion_c4_5pairs.json,STAGE1_TASK_ROOT=results/stage1/fashion_c4 \
  jobs/stage1_disjoint_c4.sh
```

This compares both-head and known-task inference, batch sizes 1/64, all five
source pairs, and native/exported source controls. Results are written to
`results/stage1/fashion_c4/inference_cost/gpu_<jobid>/`.

See [the frozen protocol](../docs/fashion-cnn.md). Reuse the existing job with
these exports for all three submissions:

```bash
export TASK_STUDY_CONFIG=configs/mnist/stage1_fashion_c4_5pairs.json
export STAGE1_TASK_ROOT=results/stage1/fashion_c4
fashion_train=$(sbatch --parsable --array=0-9%4 --time=00:20:00 \
  --job-name=equi-fashion-train --export=ALL,TASK_STUDY_STAGE=train-all-pairs \
  jobs/stage1_disjoint_c4.sh)
fashion_compare=$(sbatch --parsable --array=0-4%4 --time=00:20:00 \
  --job-name=equi-fashion-merge --dependency="afterok:${fashion_train}" \
  --export=ALL,TASK_STUDY_STAGE=compare-all-pairs jobs/stage1_disjoint_c4.sh)
sbatch --partition=rome --gpus=0 --cpus-per-task=2 --mem=8G --array=0 \
  --time=00:10:00 --job-name=equi-fashion-summary \
  --dependency="afterok:${fashion_compare}" \
  --export=ALL,TASK_STUDY_STAGE=summarize-all-pairs jobs/stage1_disjoint_c4.sh
```

Download/cache Fashion-MNIST before submission. All ten sources are new;
the arrays never reuse MNIST checkpoints. Sources, per-pair baselines,
reconstruction variants and the joined `summary/comparison.md` table live
under the separate Fashion root. Run the preflight checks before launch;
these commands do not constitute an accuracy/convergence check.

Submit from the repository root. The existing planar environment is
`${HOME}/.venvs/equi-mm`; override it with `EQUI_MM_ENV` if needed.

The new Stage 1 job is a short **CPU** two-seed smoke experiment:

```bash
sbatch jobs/stage1_mnist.sh
```

It uses `configs/mnist/stage1_smoke.json`, two CPU cores, 8 GB memory and a
15-minute limit, including checks. It does not submit a training sweep or
install dependencies. If the environment is missing, use the existing
`jobs/00_setup_environment.sh` setup job first. That older setup job installs
dependencies and downloads MNIST; it is not required on this prepared checkout.

Choose a different output directory for a rerun:

```bash
STAGE1_OUTPUT=results/stage1/my_smoke sbatch --export=ALL jobs/stage1_mnist.sh
```

The longer convergence pilot is deliberately not submitted automatically. Use
[the root README](../README.md) for its configuration and active workflow.
Earlier numbered jobs remain unchanged; see the
[historical catalog](../docs/legacy-jobs.md). Do not confuse their protocols,
checkpoint paths, or custom matchers with this new controlled study.

## CIFAR-10 residual benchmark

`stage3_residual_cifar10.sh` reuses the source/merge runners with config
`configs/cifar10/stage3_residual_c4.json`. Stages: `prepare`, `check`, `time`,
`train-pilot` (array 0–1), `train` (remaining sources 2–9), `check-merge`,
`merge` (pairs 0–4), `test`, `summarize`, `summarize-test`. It never submits
follow-ups. Select stages with `CIFAR_STAGE`; see
[the protocol and prepared commands](../docs/cifar10-residual.md).
Time one epoch and review the first two sources before training all ten.
Merging compares original scalar ZipIt, scalar ZipIt with reconstruction
fitting, regular equal means and regular full fit at one/two/six blocks.
Test evaluation requires the saved validation maps. No CIFAR Slurm jobs
were submitted by the setup itself. Subsequently, the user authorized the
first two pairs: check `28943796`, timing `28943797`, training array
`28943800` (indices 0–3, at most two A100s). Training waits for both gates;
four specialist models are scheduled. The first pair has since completed;
its depth comparison completed as trained GPU check `28944366` then
full comparison `28944367` (one/two/six blocks, four methods), both 0:0.
Partial EqZipIt task means are close to fitted scalar while retaining
invariance; full regular sharing is substantially worse on this first pair.
See the CIFAR protocol for all numbers. No remaining
source pairs or second-pair merging submitted.

The follow-up stages `check-localize` and `localize` reuse
`CIFAR_REFERENCE_TAG=20261106T134015Z` for pair zero. They freeze all maps,
extend sharing through blocks 3/4/5/6, isolate final shared BN/ReLU and save
training-only component reconstruction diagnostics. See the CIFAR protocol;
these stages never submit follow-up jobs themselves.
Submitted first-pair localization: GPU gate `28944907`, then full `28944908`
after success; tag `20261106T141351Z`, one A100 at a time for this chain.
Both completed 0:0 in 0:38/1:15. First regular accuracy drop at block 3;
largest at block 6. Separate final BN/ReLU does not restore performance;
block-6 first-BN/ReLU source reconstruction is the main local lead.

Prepared normalization intervention stages: `check-normalization` then
`normalization`, with `CIFAR_REFERENCE_TAG=20261106T141351Z`, array zero.
They change only block-6 BN1 in the saved fully shared model, comparing
baseline, corrected diagonal affine and full affine transport for all four
methods. Maps, convolutions, heads and other normalization state stay fixed;
no BN reset or source/head training. Full affine FLOPs are counted. These
stages do not submit follow-ups themselves.
Submitted 2026-11-08: gate `28997522`, full comparison `28997523` after
success; tag `20261108T140034Z`, one A100 at a time for the chain.
Both completed 0:0 (0:37/0:34). Diagonal/full BN1 transport improves feature
reconstruction but worsens accuracy for all methods; regular-full Avg
43.58→37.90/37.16%. Baselines, frozen state and symmetry verify. No further
job submitted during the results check; see the CIFAR protocol for all tables.

The subsequent authorized control uses `check-downstream` then `downstream`,
array zero and `CIFAR_REFERENCE_TAG=20261108T140034Z`. It loads the twelve
saved correction conditions and estimates only block-six BN2/final-BN
running moments, sequentially in evaluation mode with pooled FP64 moments
on the same 4,096 training images/four rotations. Baselines receive the
identical estimator; affine coefficients, heads, maps, earlier statistics
and convolution weights stay fixed. No fitting or test evaluation. The
full job depends on successful GPU integration; no automatic follow-ups.
Submitted: gate `29000062`, full `29000063` after gate success, tag
`20261108T163125Z`. One A100 at a time; 20/30-minute limits.
Both completed 0:0 (0:38/0:48). Regular-full Avg is 43.56% baseline versus
52.70/53.02% diagonal/full transport, all with matched recalibration;
symmetry retained. All twelve rows independently verify; no follow-up jobs.
Receipt: `results/stage3/cifar10_downstream_launch_20261108T163125Z/submission.json`.

## Matched residual matchers: MNIST, Fashion and CIFAR

Width scaling uses `residual_width.sh`: source check → real timing → ten
specialists → trained merge check → five six-depth comparisons → CPU
capacity/compression curves. At most two A100s concurrently. The primary
cohort is pairs 0/1 at widths ×1/×2/×4; ×2 has three additional pairs.
Frozen configs/inputs and exact stages: [width study](../docs/cifar10-width-study.md).

New-source merging uses `residual_matched.sh` with variant-check,
variant-study and variant-summary. Indices 0/1 are CLIP pairs 0/1; 2/3
are wide pairs 0/1. All six depths/four methods; complete-source gates only.
Queue after training array 29024355 to retain at most two total GPUs.
One-hour check/two-hour full limits accommodate wider CPU matching.
Prototype readout and automatic-recovery caveats:
[variant merging](../docs/cifar10-variant-merging.md).
Submitted `20261109T143347Z`: gates `29031894` depend on source array
`29024355`, comparisons `29031895` depend on gates, summaries `29031896`
depend on comparisons. Source training/merge GPU arrays do not overlap.

CIFAR source variants use the existing `stage3_residual_cifar10.sh`:
`variant-check` and `variant-time` arrays 0–1%2 select CLIP targets/current
width and ordinary heads/width x2. `variant-train` array 0–7%2 trains four
specialists per setting after gates/timing. Indices 0–3 are CLIP A0/B0/A1/B1;
4–7 wide A0/B0/A1/B1. Both configurations declare seeds 0/1, 200 epochs and
the same CIFAR SGD/data pipeline. One A100/task, at most two total, four-hour
source limit and invalid-dependency cancellation. Timing checks a buffered
estimate against that limit; scripts submit nothing automatically. Protocol:
[CIFAR source variants](../docs/cifar10-source-variants.md).
Submitted tag `20261109T122554Z`: GPU checks `29024351`, timing `29024354`
after checks, source array `29024355` after timing. Maximum two A100s;
training/timing results pending. Receipt:
`results/stage3/cifar10_source_variants_launch_20261109T122554Z/submission.json`.

The subsequent frozen-map extension uses `MATCHED_STAGE=depth-check|depth|depth-summary`,
the same 0–11 cohort and `MATCHED_REFERENCE_TAG=20261109T105349Z`. It adds
depths 3/4/5, rechecks depth two and retains all original curve rows. No
matching/fitting/training is repeated. Outputs use `matched-depth_<tag>`;
central summaries use `matched_residual_depth_launch_<tag>/summary/`.
Submitted tag `20261109T114902Z`: gates `29020346`, full `29020347` after
gates, summaries `29020350` after full completion. GPU arrays cap at two
A100s; 20-minute GPU and 5-minute CPU limits. Results pending. Receipt:
`results/matched_residual_depth_launch_20261109T114902Z/submission.json`.

`residual_matched.sh` runs the cross-dataset matched fitted-matcher study
without training sources. `MATCHED_STAGE=check|study|summary` and a fixed
`MATCHED_RUN_TAG` are required. Indices 0–4 are MNIST pairs, 5–9 Fashion,
10–11 CIFAR. Gate indices 0,5,10 precede the complete 0–11 array; cap both
GPU arrays at two simultaneous A100s. A CPU summary uses array index zero
after every full job succeeds. It checks exactly five/five/two completed
pairs, preserving per-dataset results and paired differences. Invalid
dependencies cancel. No follow-up is submitted by the script itself.
The same four methods, 1/2/6 depths and full-depth normalization control are
evaluated on every pair. [Full protocol](../docs/matched-residual-comparison.md).
Submitted 2026-11-09, tag `20261109T105349Z`: gate `29016007`, full array
`29016008` after all gates pass, CPU summaries `29016011` after all full jobs
pass. All completed 0:0; full jobs took 3:08–3:26 each. All twelve pairs,
216 prediction rows, 504 fitted maps and aggregate/paired summaries verify.
No further jobs submitted during the check. Receipt:
`results/matched_residual_launch_20261109T105349Z/submission.json`.

## Separate-task small CNN

Completed source training array `28821419` and merge job `28821625`. See
[the results](../docs/disjoint-cnn-findings.md). Both use
`configs/mnist/stage1_disjoint_c4.json` and one A100 per task. Reproduce with:

```bash
task_train_job=$(sbatch --parsable jobs/stage1_disjoint_c4.sh)
sbatch --array=0 --job-name=equi-task-merge \
  --dependency="afterok:${task_train_job}" \
  --export=ALL,TASK_STUDY_STAGE=merge jobs/stage1_disjoint_c4.sh
```

If training has already completed and its jobs have expired from the scheduler,
submit merging without the dependency after checking both source completion
markers. Override `STAGE1_TASK_ROOT` for a new experiment; the same value must
be exported to both submissions. The job supports train and merge stages and
does not install dependencies. The official ZipIt checkout must exist at
`.deps/ZipIt` at the revision recorded in `patches/zipit/README.md`.

## Five independent source pairs

The original (0,10000) pair is reused. Config
`configs/mnist/stage1_disjoint_c4_5pairs.json` declares replicates 0..4.
The following submits exactly eight new models, four comparisons, and a CPU
aggregation job; the completed experiment can be inspected without resubmitting.

```bash
task_source_array=$(sbatch --parsable --array=0-7%4 --job-name=equi-c4-seeds \
  --export=ALL,TASK_STUDY_STAGE=train-pairs jobs/stage1_disjoint_c4.sh)
task_merge_array=$(sbatch --parsable --array=1-4%4 --time=00:30:00 \
  --job-name=equi-c4-pairmerge --dependency="afterok:${task_source_array}" \
  --export=ALL,TASK_STUDY_STAGE=merge-pairs jobs/stage1_disjoint_c4.sh)
sbatch --partition=rome --gpus=0 --cpus-per-task=2 --mem=8G --array=0 \
  --time=00:10:00 --job-name=equi-c4-summary \
  --dependency="afterok:${task_merge_array}" \
  --export=ALL,TASK_STUDY_STAGE=summarize jobs/stage1_disjoint_c4.sh
```

Completed jobs: `28822816`, `28822946`, `28822951`, respectively. Source array
indices 0/1 train A1/B10001, 2/3 A2/B10002, 4/5 A3/B10003, 6/7 A4/B10004.
Each merge task writes an isolated output directory, so reports do not collide.
The final summary reads the original result directory and all four new ones,
verifies matching protocols and unique source checkpoint hashes, and reports
sample SD and paired differences. Pair zero remains unchanged. Both all-five
and new-four-only summaries are saved, since the original pair motivated the
replication. `--replicates` selects a shard without changing training settings.

## Weakest-pair orbit diagnostic

Completed job `28824350` reuses source seeds 1 and 10001 and the frozen calibration data.
It compares projection-only and actual shared-prefix constructions and tests
regular-only versus mixed-orbit Ward matching. No source retraining is done.

```bash
sbatch --array=0 --time=00:30:00 --job-name=equi-c4-orbits \
  --export=ALL,TASK_STUDY_STAGE=weak-pair jobs/stage1_disjoint_c4.sh
```

Outputs go to `results/stage1/disjoint_c4/weak_pair_orbits/`. Reruns must select a
fresh directory through `STAGE1_DIAGNOSTIC_OUTPUT`; existing diagnostics are not
overwritten. See [the constraint audit](../docs/weak-pair-constraints.md).

## Reconstruction depth curve (four and six shared convolutions)

Run both frozen variants on all five pairs without source training:

```bash
sbatch --array=0-4%4 --time=00:30:00 --job-name=equi-orbit-depths \
  --export=ALL,TASK_STUDY_STAGE=orbit-depths jobs/stage1_disjoint_c4.sh
```

Each task reuses the exact first two maps from the completed two-layer run,
extends matching to layers 3..6, and evaluates shared prefixes of depths four
and six. Outputs are isolated under
`results/stage1/disjoint_c4/orbit_depths/pair_<id>/`. Depth-six tests verify
that copying occurs before the source group pooling, with a single shared
convolution backbone and separate task readouts. Existing results are preserved.

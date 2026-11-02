# Spherical MNIST classifiers

The official [S2CNN repository](https://github.com/JanEGerken/sem_seg_s2cnn)
from [Equivariance versus Augmentation for Spherical Images](https://arxiv.org/pdf/2202.03990)
is checked out under `.deps/sem_seg_s2cnn`, pinned at
`9a7093e28704cc3c317fa68d4f41ae3ef461c93d`. A separate LieLearn checkout and
Python environment keep this experiment independent of planar MNIST and QM9.

## Models and protocol

- **S2CNN:** the provided `examples/mnist/run.py::S2ConvNet_deep`, unchanged in
  layer structure, 156,882 parameters, input bandwidth 30 (60 x 60 samples).
- **CNN:** the provided `run_classic.py::ConvNet` topology, retaining two 5 x 5,
  stride-3 convolutions and its classifier. Channel widths are adjusted to 51/102
  to match the S2CNN: 156,988 parameters, a 0.068% difference.

These are the public examples, with a width-matched ordinary baseline, not an
exact reproduction of the paper's randomly selected classification architectures.
The compatibility patch preserves the spherical kernels and ports removed
NumPy/PyTorch APIs and the CUDA compilation interface. See
[patch provenance](../../patches/sem-seg-s2cnn/README.md).

Both architectures train seeds 0 and 1 on the same 55,000 original MNIST training
images. The remaining 5,000 original training images form validation. Splitting
happens before projection or rotation. Training uses fresh, per-image Haar SO(3)
rotations and the upstream projection/interpolation stencil, with inputs scaled
to [0,1]. Seed-matched image order and rotations are shared between architecture
families. Validation has one fixed nonrotated and one fixed rotated projection
per image, shared by all runs. Best checkpoints use rotated validation accuracy.
The official test set is not evaluated. This differs from the paper's specific
augmentation comparison and is intended as a controlled merging baseline.

The pilot config uses the examples' architecture-specific Adam learning rates,
20 maximum epochs, gradient clipping, and early stopping after six epochs without
validation-accuracy improvement. It is recorded in
[`configs/spherical_mnist/pilot.yaml`](../../configs/spherical_mnist/pilot.yaml).

## Reproduce setup

```bash
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1
python -m venv .deps/spherical-mnist-env
source .deps/spherical-mnist-env/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.6.0 torchvision==0.21.0
python -m pip install -r experiments/spherical_mnist/requirements.txt setuptools wheel
python scripts/setup_spherical_mnist.py
python -m pip install --no-build-isolation --no-deps -e .deps/spherical-lie-learn -e .deps/sem_seg_s2cnn
python experiments/spherical_mnist/run.py check --device cpu
```

The setup script refuses unrelated checkout edits. GPU launchers prioritize the
pinned PyTorch CUDA libraries while loading toolkit headers for NVRTC. Generated
Fourier tables and compiled kernels use process-safe local caches under
`.cache/spherical_mnist/`. The shared validation projection cache and split
artifacts live under `data/spherical_mnist/`.

## GPU checks, timing, and training

```bash
sbatch jobs/28_setup_spherical_mnist.sh
```

This job checks CPU/GPU forward outputs and input/parameter gradients for S2 and
SO3 convolutions; validates general spectral SO(3) equivariance, projection,
optimizer steps, and strict reloads; prepares validation data; then runs one
complete training/validation epoch per architecture. Only after both benchmarks
succeed does it submit two training arrays (seeds 0/1 for each family). Wall-time
requests use the measured one-epoch cost, 20 planned epochs, a 30% margin, and ten
additional minutes. Benchmark estimates include cold setup and an extra strict
reload evaluation, so they are conservative. Estimated SBU values assume the
current A100 charge of 128 SBU per GPU hour. These timings do not include queueing.

Timing outputs and submitted training IDs:
`results/spherical_mnist/timing/job_<jobid>/`.
Training outputs:
`results/spherical_mnist/classification/{s2cnn,cnn}/seed_{0,1}/`.
Each run saves config, upstream/patch/code provenance, exact image splits,
per-epoch metrics, best/last state dictionaries, optimizer and random states,
validation invariance diagnostics, and `complete.json`. Existing outputs are
protected from accidental overwrite. Final validation rechecks the best checkpoint.

Direct commands are available through `run.py prepare`, `check`, `benchmark`, and
`train --family ... --seed ... --output-dir ...`. The dispatcher can be rerun
without resubmitting already recorded architecture arrays.

## Separate digit tasks

The separate-task experiment trains the S2CNN on digits **0--4** and **5--9**,
each with independent seeds **2 and 3** and a five-class classifier. Local labels
0--4 map to the task's ordered original digit IDs. Both tasks filter the existing
split before training, reusing its fixed validation projections: digits 0--4
have **28,018 training / 2,578 validation** examples; digits 5--9 have
**26,982 / 2,422**. Their unions recover the original 55,000/5,000 split. The
backbone, Haar rotation augmentation, optimizer settings, 20-epoch maximum and
six-epoch early stopping follow the original pilot. Task labels, counts, mappings
and exact image indices are saved with every checkpoint.

GPU task-check job **28633492** checks disjoint partitions and label mappings,
five-class forward/backward/evaluation and strict checkpoint reload, plus
compatibility with the original ten-class checkpoints. Training arrays
**28633499** (digits 0--4, seeds 2/3) and **28633501** (digits 5--9, seeds 2/3)
depend on its success, with 45-minute limits per run. Outputs live under
`results/spherical_mnist/classification/{digits0_4,digits5_9}/s2cnn/seed_{2,3}/`.
Submission metadata is in `results/spherical_mnist/separate_tasks/training_jobs.json`.

```bash
# Data counts and class mappings, without training:
python experiments/spherical_mnist/run.py prepare --task digits5_9
# Five-class task checks on an allocated GPU:
python experiments/spherical_mnist/run.py check-tasks --device cuda
# Direct training example:
python experiments/spherical_mnist/run.py train --family s2cnn --task digits5_9 \
  --seed 2 --output-dir results/spherical_mnist/classification/digits5_9/s2cnn/seed_2
```

The cross-task pairs are task A seed 2 / task B seed 3 and task A seed 3 /
task B seed 2. The four checkpoints also support within-task seed controls.
Existing ten-class merge phases still load the original seed-0/1 checkpoints;
the separate-task sweep below uses explicit task heads and label mappings.

### Separate-task partial merging

Array **28651430**, tasks 0--3, runs `cross23`, `cross32`, `sameA`, and `sameB`.
Each job first checks official-code conformance and native/staged agreement,
then duplicate/permuted-copy recovery for both source checkpoints at both beta
values. Failed automatic recovery stops the job before independent merging.
Full-width concatenation must reproduce both original heads, and compact
execution is checked against literal source operations. Old ten-class bundles
and new five-class separate-head bundles both pass reload checks.

The sweep uses the fixed constant-feature fallback with unchanged official
greedy matching and coefficients, alpha 0.3, beta 0.125/1, and depths
**0, 1, 2, 3, 4, 5, 7, 9**. Zero is the unmerged pair, included once; nine merges
all hidden stages while preserving the two original output heads and their
input BatchNorms. Each merge coefficient acts on an entire SO(3) field; internal
orientation alignment is still the identity. Matching uses 1,024 training
images, equally sampled from the two tasks for cross-task pairs. Labels select
task membership only and do not enter feature similarity or weight fitting.

Both task-known five-class accuracies are reported before and after BN reset,
along with cross-task joint ten-digit accuracy from raw concatenated logits,
paired-view consistency, actual parameter count, and savings versus two sources.
Same-task controls retain two heads and report each separately. BN reset replays
the full union of the source training sets with identical image order/rotations
for every variant: 55,000 images for cross-task pairs or the task's own training
subset for within-task controls. The unmerged baseline undergoes the same
reset, exposing any effect of pooling the task distributions. Learned parameters
remain unchanged; no optimizer, head calibration, or test data is used.

```bash
sbatch --array=0-3%4 --time=01:30:00 \
  --export=ALL,SPHERICAL_MERGE_PHASE=task-sweep \
  jobs/30_merge_spherical_mnist.sh --calibration-examples 1024
```

Reports, exact matching maps, before/after checkpoints, original-digit labels,
predictions and calibration/BN/validation indices are saved under
`results/spherical_mnist/merging/task_sweeps/job_28651430/{cross23,cross32,sameA,sameB}/`.
Each job protects existing outputs and requests at most 90 minutes.

### Evaluation using the official ZipIt logit protocol

```bash
python experiments/spherical_mnist/zipit_protocol.py task-report --device cpu \
  --parent-run results/spherical_mnist/merging/task_sweeps/job_28651430
```

The regenerable `zipit_evaluation/` report and CSV contain **Joint, Per Task Avg,
Task A, Task B**, parameter counts and savings, for every beta/depth, both seed
pairings, and the mean over both pairings. Both original and reset BN results
are retained. Every metric row is verified by running the unchanged pinned
`evaluate_logits_alltasks` function on the stored predictions. No model inference
or fitting is needed.

Important correction: the original task-sweep reports' joint accuracy used raw
concatenated logits. The official logit evaluator instead applies softmax within
each task, adds its fixed offset, and selects globally across classes. The new
report uses that exact procedure for **Joint**, preserving the old metric as
**Raw Joint**. Task-specific accuracies and their unweighted average are
unchanged. For `cross23`, beta 0.125, depth 7, this gives **43.08% Joint**,
**76.53% Per Task Avg**, **80.02% Task A**, **73.04% Task B**, versus **33.60% Raw
Joint**. Across both seed pairs at that configuration, Joint is **33.50%** and
Per Task Avg is **55.84%**, with **47.85%** parameter savings. The unmerged pair
averages **96.37% Joint / 99.44% Per Task Avg** after BN reset.

These metrics match the official logits evaluator, while the independent
five-class heads and spherical architecture/training differ from the paper's
CLIP-style training setup. Historical job outputs remain untouched; new sweep
JSON additionally records `zipit_joint_rotated_accuracy`, while the historical
`joint_rotated_accuracy` key retains its raw-logit meaning for compatibility.

## Merging later

Train and merge within each architecture first: S2CNN with S2CNN, CNN with CNN.
Pass duplicate/reparameterized-copy controls before independently trained merges;
then compare raw and corrected maps with fixed matching decisions. Add
complementary digit subsets only after same-task controls work.

S2CNN's input lives on S2, while hidden group features live on continuous SO(3).
Begin with field mixing at identity internal alignment. Right-regular alignment
in the chosen sampled/spectral representation needs its own intertwining and
parameter-family closure checks. Numerical SO(3) interpolation/truncation errors
must be measured separately; the exact finite-group permutation assumptions and
C4 numerical tolerances do not transfer automatically.

## Historical unrecalibrated merging sweeps

These runs are retained as historical baselines. They use a custom matcher and
fold original BatchNorm statistics without recalibration. They are **not a
faithful official ZipIt evaluation protocol**. Use the audited runner below for
new baseline experiments.

`merging.py` is the reusable adapter and runner for both families. Native S2/SO3
kernels are transformed on their input/output field axes, with the upstream
width-dependent kernel scaling accounted for. The original kernel grids and
bandwidths are retained. This first sweep uses identity internal orientation
alignment, so no SO(3) interpolation is used for matching or parameter transport.

The two phases use `jobs/30_merge_spherical_mnist.sh`, with array index 0 for
S2CNN and 1 for CNN. Submitted on 2026-10-27:

- Controls: **28628173**.
- Sweeps: **28628222**, dependent on successful completion of the whole controls
  array, with invalid dependencies cancelled automatically. CNN completed.
- S2CNN-only rerun: **28629312**, after fixing an ASCII-locale report-writing
  failure by setting `PYTHONUTF8=1` in the launcher. Adapter/matching code is
  unchanged and the same passed controls are reused.

Controls cover input-side evaluation BatchNorm folding; compact native execution
against a literal source-operation reference; constant-input affine bias closure;
whole-field affine maps commuting with a general spectral SO(3) rotation; exact
duplicate and permuted copies using both known and automatically recovered
matches; partial/full merging; lossless concatenation; rotated-input coordinate
controls; and strict checkpoint reloads. Trained controls use 256 training images.

Sweeps use 1024 training images with fixed Haar rotations for matching and
preactivation moments. They evaluate the existing fixed rotated/nonrotated views
of all 5000 validation images. The training/validation image IDs and source
checkpoint hashes are checked against the training runs. Labels are used only
for reporting validation metrics; the official test set remains untouched.
Post-ReLU correlations use shared sampled group coordinates, drawn according to
SO(3) Haar quadrature weights. Matching uses a nested complete-link ZipIt path
with alpha 0.3 and beta 1.0, permitting within-source matches. Pearson
correlations involving a constant post-ReLU feature are undefined and fall back
to preactivation correlation; equal constant preactivations score one. A 1e-8
preactivation-correlation tie-break handles remaining roundoff ties. GPU controls
and sweeps disable TF32, and parameter transport accumulates in float64 before
storing native float32 kernels.

Both projection modes use identical clusters. Raw merging forms the native
`M W^oplus U` layers and uses ReLU. Corrected merging uses affine maps
`E = M T` and `C = T^-1 U`, forms the corresponding affine linear layer, and
**retains `E ReLU(C z)` as its activation**. A standard ReLU would not in general
implement the corrected operation. Statistics are constant over the entire
spatial/group domain. BatchNorm is folded into following linear layers using
source running statistics; there is no training or normalization recalibration.

Width ratios 0.9375, 0.875, 0.75, and 0.5 refer to the **combined** two-source
width, rounded upward per layer. Ratio 0.5 therefore returns each hidden layer
to one source model's width. S2CNN prefix depths are 1, 3, 5, 7, and 9 hidden
layers (seven convolutional layers plus two classifier hidden layers); CNN depths
are 1 and 2. Original source suffixes are retained after partial zipping. A fully
zipped model also combines the final linear classifier. An independent mean-logit
ensemble and full-width concatenation provide lossless controls. This yields 42
S2CNN variants and 18 CNN variants, in addition to the original models.

Outputs:

```text
results/spherical_mnist/merging/controls/job_28628173/{s2cnn,cnn}/
results/spherical_mnist/merging/sweeps/job_28628222/cnn/
results/spherical_mnist/merging/sweeps/job_28629312/s2cnn/
```

Each sweep writes `report.md`, `summary.json`, `matching.json`, exact split IDs,
validation logits, and self-contained compact/partial model bundles. Every
variant checks literal-reference agreement and strict reload predictions. Independent
compact/literal executions use a normwise tolerance (RMS: 1e-3 absolute plus
1e-3 relative; maximum: 1e-3 absolute plus 2e-3 relative to the reference maximum),
and retain the measured discrepancies. Exact-copy controls keep elementwise
atol=1e-3/rtol=5e-4. This distinguishes different float32 evaluation orders in
deep corrected models from source-equivalence controls. Reports
include both-view accuracy, rotated cross-entropy, paired-view probability
consistency, parameter counts, and checkpoint bytes. View consistency includes
source discretization/aliasing effects and is not an exact SO(3) invariance test.
Results are an exploratory validation sweep; all variants are reported.

Reproduce on an allocated GPU:

```bash
python experiments/spherical_mnist/merging.py check --device cpu
python experiments/spherical_mnist/merging.py controls --family s2cnn --output-dir results/spherical_mnist/merging/controls/new_s2cnn
python experiments/spherical_mnist/merging.py sweep --family s2cnn --controls-dir results/spherical_mnist/merging/controls/new_s2cnn --output-dir results/spherical_mnist/merging/sweeps/new_s2cnn
```


## Audited ZipIt baseline (current)

The active baseline is `zipit_protocol.py`; it reuses the pinned official
[`match_tensors_zipit`](https://github.com/gstoica27/ZipIt/blob/1b6ca40ba7fa6203b3bb5511d404f756d3274372/matching_functions.py)
without rewriting its matching algorithm. The upstream graph runner does not
support S2/SO3 convolutions or BN1d directly, so the adapters remain ours and are
tested against the upstream handlers. Pin/license details are in
[patches/zipit/README.md](../../patches/zipit/README.md).

| Component | Historical sweep | Audited baseline |
|---|---|---|
| Matching | Custom complete-link/budget implementation | Exact pinned official function and coefficients |
| Constant-feature correlations | Custom preactivation fallback | Official covariance normalization and epsilon; degeneracies recorded |
| BatchNorm | Source statistics folded permanently | Explicit normalization, official affine-parameter propagation, then running-statistic reset |
| Recalibration | None | One complete augmented pass over all 55,000 training images |
| Activation | Raw and experimental affine-corrected | Ordinary ReLU only |
| Compression | Multiple widths with our custom path | Official two-source r=0.5; partial/full depth |
| Outputs | Validation sweep | Same weights/maps evaluated before and after BN recalibration |

The baseline uses alpha=0.3 and reports beta=0.125 (upstream default) and beta=1.0
(previous unrestricted budget) separately. It does not select a best setting or
claim a test result. S2CNN depths are 1, 3, 5, 7, 9; CNN depths are 1, 2. No
internal SO(3) orientation alignment is introduced by this protocol correction.

Conformance checks require exact matching-matrix serialization, Conv/Linear and
BN parameter transformations agreeing with the official code, and the BN1d reset
matching the exact upstream BN2d reset on equivalent fixtures. Oracle duplicate
and permuted-copy controls validate native model transport independently of
matching. The official greedy matcher's automatic duplicate recovery is reported
as a **separate diagnostic**, including failures due to degenerate features; it
is not silently replaced by another matching rule or conflated with adapter
correctness. The sweep's gate concerns code conformance and exact transport.

Statistics are reset using cumulative moving averages (`momentum=None`), a fixed
training-image permutation, and fresh Haar SO(3) augmentation replayed identically
for each variant. Labels are never consumed by matching or recalibration.
Learned parameters must remain bit-for-bit unchanged during reset. Calibration
IDs and all BN training IDs are saved and checked to exclude validation images.
The official test set remains unused. Original models and the mean-logit ensemble
are evaluated both before and after the same BN reset for comparison.

The code preserves an explicit distinction between mathematical and numerical
adaptations: whole-field mixing for S2/SO3 kernels, Haar-weighted coordinate
sampling, float64 moment accumulation, BN1d support, and FP32 evaluation are
recorded in provenance. Official matching is restricted to r=0.5 because its
implementation infers the number of sources from r; varying r for intermediate
widths would change its source bookkeeping.

```bash
python experiments/spherical_mnist/zipit_protocol.py setup
python experiments/spherical_mnist/zipit_protocol.py check --device cpu
sbatch --export=ALL,SPHERICAL_MERGE_PHASE=official-controls jobs/30_merge_spherical_mnist.sh
# After recording that controls job ID:
sbatch --dependency=afterok:CONTROLS_JOB --kill-on-invalid-dep=yes --export=ALL,SPHERICAL_MERGE_PHASE=official-sweep,SPHERICAL_CONTROLS_JOB=CONTROLS_JOB jobs/30_merge_spherical_mnist.sh
```

Controls write `results/spherical_mnist/merging/official_controls/job_ID/FAMILY/`;
sweeps write `results/spherical_mnist/merging/official_sweeps/job_ID/FAMILY/`.
Every variant retains before/after validation logits, reset diagnostics, compact
checkpoints, reload verification, actual parameter counts, and source/code hashes.
The default job phase is now the audited controls, rather than the legacy runner.


Audited jobs submitted on 2026-10-27:

- **28630763:** both architecture control tasks completed. Official Conv/Linear/BN
  handler parity, BN reset parity, oracle exact-copy transport, and reload checks
  passed.
- **28630792:** before/after recalibration sweeps, gated on those conformance checks.

The automatic duplicate diagnostics failed for both beta values on both trained
architecture families, despite exact known-correspondence transport passing.
This is retained as an open matching-quality diagnostic; the conformance gate
must not be described as successful automatic duplicate recovery. The strict
baseline uses the official matcher unchanged, making that behavior observable
rather than hiding it behind our earlier custom dead-feature fallback.
The machine-readable record is
`results/spherical_mnist/merging/protocol_audit.json`.


### Duplicate failure localized

`zipit_protocol.py trace` records every greedy merge by observing the unchanged
official function, verifies its output matrices remain identical, and compares
source-coordinate activations layer by layer. It also isolates each interface,
separates upstream epsilon from cluster choices, and includes a known-copy-only
similarity counterfactual. A minimal three-feature reproduction requires neither
trained checkpoints nor equivariance.

The S2CNN trace (job **28631206**) locates the first material post-ReLU divergence
at convolution 4; the CPU CNN trace locates it at convolution 1. Calibration-zero
features get zero correlation with their identical copies. Repeated matching
then joins active clusters rather than pairing those zero features. Restoring
score one only for known identical pairs eliminates the large duplicate errors;
this uses oracle information and is not a general proposed fix.

Full evidence: `results/spherical_mnist/merging/duplicate_traces/findings.md`.
S2CNN trace: `duplicate_traces/job_28631206/s2cnn/` under the merging results;
CNN trace: `duplicate_traces/cnn_cpu_audit/`. The reusable job phase is
`SPHERICAL_MERGE_PHASE=duplicate-trace`. These diagnostics do not use test data
or alter source checkpoint parameters.

### Constant-feature fallback experiment

`--matching-policy constant-fallback` is a separately named adaptation of the
similarity metric. The pinned official greedy function, merge coefficients,
ReLU, kernel transport, and BN reset procedure remain the same. It uses no
known identities, oracle correspondences, channel indices, or labels.

For every feature pair:

1. If both post-ReLU variances are at least `1e-7`, retain the official score
   exactly. This threshold is the official correlation normalization floor, so
   the adaptation also covers low-variance signals whose self-correlation is
   attenuated by that floor.
2. Otherwise, compare preactivations using Pearson correlation without the
   absolute denominator floor, provided both pre variances exceed `1e-12`.
3. If either preactivation is also constant to that tolerance, use
   `1 - E[(x-y)^2] / (E[x^2] + E[y^2] + 1e-12)`. Equal constants receive score
   one; different constants are compared by reconstruction error rather than
   blindly equated.

All moments use the same sampled training activations. Features observed as
constant are not assumed to be globally dead and are not deleted. The policy
changes matching decisions, not the network's activation function.

Synthetic checks cover unchanged well-conditioned matches, duplicate/permuted
recovery with variable negative preactivations and tiny positive activations,
distinct constant values, and score equivariance to arbitrary channel reorderings.
Trained controls use **1024** calibration images, matching the independent sweep.
The fallback sweep is strictly blocked unless automatic duplicate and
permuted-copy recovery pass for both beta values in both architecture families.
Layerwise agreement with known correspondences is also recorded.

Submitted jobs:

- **28631682:** fallback controls for S2CNN and CNN.
- **28631688:** paired official/fallback independent-model sweeps, dependent on
  successful completion of those controls.

The paired sweep computes both policies from the same source activations and
uses identical training-image/rotation replay for BN reset. It compares beta
0.125 and 1.0, and the existing partial/full merge depths at one-model width.
There are 22 S2CNN and 10 CNN variants including lossless controls. All 5000
validation images are evaluated before and after recalibration; test images
remain unused. This is a controlled matching-policy comparison, not a claim that
duplicate recovery guarantees successful independent-model merging.

```text
results/spherical_mnist/merging/fallback_controls/job_28631682/{s2cnn,cnn}/
results/spherical_mnist/merging/fallback_sweeps/job_28631688/{s2cnn,cnn}/
```


Fallback controls **28631682 passed** for both families, both beta values, and
both duplicate/permuted-copy cases. All nine S2CNN and both CNN layer partitions
match the known correspondences, without using those correspondences to compute
scores. Maximum probe logit differences are 7.44e-4 (S2CNN) and 1.87e-4 (CNN),
consistent with the earlier upstream-epsilon-only controls. The paired sweep
28631688 was released by the gate; these checks establish duplicate recovery,
not independent-model accuracy.

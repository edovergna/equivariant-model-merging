# QM9 Platonic Transformer experiments

The active code has one command interface:

```bash
python experiments/qm9/run.py --help
python experiments/qm9/run.py check
```

Run from the repository root in `.deps/platonic-qm9-env`. The six modules are:

| Module | Responsibility |
|---|---|
| `run.py` | Merge, evaluate, benchmark, and check commands |
| `runtime.py` | Pinned upstream import, endpoint/split validation, data loading, inference/reload checks |
| `matching.py` | Activation correlations, compatible matching, field clustering, merge construction |
| `coordinate_maps.py` | Exact compatible coordinate transports |
| `multitask_model.py` | Actually shared encoder prefixes, separate task heads, self-contained checkpoint bundles |
| `checks.py` | Synthetic CPU checks for training, coordinates, clustering, partial/full sharing |

The derivation of admissible coordinate changes is in
[coordinate_changes.md](coordinate_changes.md).

## Setup and training

Upstream: https://github.com/niazoys/PlatonicTransformers, MIT, pinned revision
`fd4b2c86e3d00d8f80dfbb67f8c600dbcf793f22`. The ignored checkout is
`.deps/PlatonicTransformers`; the reviewable trainer patch is
`patches/platonic-transformers/qm9-training.patch`.
`python scripts/setup_platonic_qm9.py` applies/verifies it and refuses unrelated edits.

```bash
sbatch jobs/15_setup_platonic_qm9.sh
# Optional one-epoch runtime estimate, after setup:
sbatch jobs/15b_time_platonic_qm9.sh
# Alpha seeds 0 and 1:
sbatch --time=14:00:00 jobs/16_train_platonic_qm9.sh
# Other properties use the same training launcher; the array index is the seed:
sbatch --array=0 --time=14:00:00 --export=ALL,QM9_TARGET=mu jobs/16_train_platonic_qm9.sh
sbatch --array=0 --time=14:00:00 --export=ALL,QM9_TARGET=gap jobs/16_train_platonic_qm9.sh
```

Outputs are `results/qm9/<target>_pilot/seed_<seed>/`. Existing runs are protected
against overwriting; choose a fresh seed or explicitly resume through the trainer.
Setup uses an isolated Python 3.11 / CUDA 12.4 / Torch 2.6 environment and prepares
QM9 before parallel training. Override it with `PLATONIC_QM9_ENV`.

The pilot has four blocks, hidden dimension 384, 48 configured heads, octahedral
rotation frames, learned APE/RoPE, batch size 32, and 200 epochs. It uses k-hot
atom features, the scatter backend, rotation augmentation, no compilation/EMA,
and no early stopping. It is not a reproduction of the upstream benchmark.
See `configs/qm9/pilot.yaml` and `configs/qm9/smoke.yaml`.

All properties share split seed 42: 110000 training and 10000 validation molecules,
with the remainder reserved for test. Each run saves exact indices, its effective
configuration, provenance, train-only normalization statistics, CSV metrics,
best/last checkpoints, and `complete.json`. Normalization is stored in checkpoints;
there is no shared statistics cache. Test evaluation is disabled. Model seed 0
across properties controls initialization; alpha seed 1 provides an independent
initialization comparison. The trainer redirects energy names `U0`, `U`, `H`, `G`
to their atomization versions.

## Merge and evaluate

The full graph-wrapped reference is available separately from the earlier
aligned-native hybrid:

```bash
sbatch --time=00:45:00 --export=ALL,QM9_MERGE_COMMAND=graph-merge jobs/26_merge_platonic_qm9_multitask.sh
# Or on an allocated GPU:
python experiments/qm9/run.py graph-merge --output-dir results/qm9/graph_merging/new_run
python experiments/qm9/run.py check graph
```

This version implements node-wise `M f^oplus U` throughout the shared graph.
It clusters residual and FFN-hidden fields on training activations. Normalization
outputs remain concatenated, preserving both normalized streams without an
additional lossy projection. A common residual map is tied across all additions/identity edges;
its `M U = I` preserves identity skips. Norms are evaluated separately on the
reconstructed source inputs, then their output features are merged. Attention
keeps both original coupled attention/RoPE computations and merges their outputs.
APE keeps both source encoders and merges the encoded features, never their
frequencies. Linear embedding/FFN maps are absorbed exactly into native group
convolutions. Copying/permutation unmerges commute with shared pointwise GELU,
so its wrapped operation simplifies exactly. There are no parameter-averaging
shortcuts or fitted interfaces/output calibrations in this reference.

The sweep uses 0, 1, 2, 3, or 4 shared blocks for all three property pairs, with
phase-blind and group-aware maps. Original suffixes/heads receive reconstructed
source coordinates via the split's unmerge; each target keeps its normalization.
A full-depth concatenation control performs no feature compression and must
reproduce both specialists on full validation. Tests also compare compact blocks
against literal source-operation wrapping, verify noncommutative affine
absorption, all rotations, and strict reloads of the new
`platonic-qm9-wrapped-graph-v1` bundles. Existing native bundles remain supported.

Outputs are `results/qm9/graph_merging/job_<jobid>/`. The report records per-task
MAE and actual parameters, checkpoint bytes, and two-task batch latency. Keeping
two attention/normalization branches can reduce computational savings; shared
depth alone is not a speedup claim. Dense affine concatenation is an intentionally
uncompressed correctness control and can use more storage/computation than the
two source implementations. Matching uses 1024 training molecules without target
labels, validation reports all 10000 molecules, and test data stay untouched.

To locate compression damage using the exact saved group-aware maps:

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=diagnose jobs/26_merge_platonic_qm9_multitask.sh
# Optional custom parent run or validation size, on an allocated GPU:
python experiments/qm9/run.py diagnose --parent-run results/qm9/graph_merging/job_28423865 --validation-examples 2048 --output-dir results/qm9/graph_diagnostics/new_run
```

This runs intact specialists side by side and inserts selected `U M` projections:
embedding/APE output, each post-attention residual, each pre-GELU FFN hidden
state, and each block output. It reports every single projection, cumulative
projections in forward order, residual-only and hidden-only compression, and
post-GELU alternatives. Maps and checkpoint hashes come from the parent run;
there is no rematching, fitting, or test evaluation. Each of the three task pairs
uses the same first 2048 validation molecules. Reports include both task MAEs,
deviation from source predictions, correlations, and local reconstruction errors.
Before each pair, disabled interventions must reproduce the independent model,
and all interventions must reproduce the fully graph-wrapped model on a probe.
Synthetic checks cover that equivalence and isolated intervention equivariance.
Results go to `results/qm9/graph_diagnostics/job_<jobid>/`, with one summary and
prediction archive rather than separate checkpoints for each intervention.

Self-merge controls exercise the unchanged graph pipeline on each trained
specialist and either an identical copy or an exactly reparameterized copy:

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=self-check jobs/26_merge_platonic_qm9_multitask.sh
python experiments/qm9/run.py self-check --output-dir results/qm9/self_merge_controls/new_run
```

The reparameterization jointly transports residual fields, APE, normalization,
FFN/readout hidden fields, attention heads, and rotary pairs. Its predictions
must match the source on all 2048 diagnostic validation molecules before merging.
Automatic group-aware matches use the same 1024 training calibration molecules,
alpha=0.3, beta=1.0, and global residual map as the task-pair experiments. A
known-correspondence control bypasses matching using the inverse generated
coordinate plans; all other graph operations and compression widths are the same.
Both methods are checked at shared depths 1, 2, 3, and 4 for alpha, mu, and gap.
Reports record source equivalence, activation reconstruction, both output MAEs,
prediction equality within atol=1e-4/rtol=1e-6, equivariance, and bundle reloads.
The report retains failures rather than hiding them; `complete.json` contains an
explicit overall `passed` flag. No source checkpoint is modified. Outputs go to
`results/qm9/self_merge_controls/job_<jobid>/`.

For gentle compression between different checkpoints:

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=pair-probe jobs/26_merge_platonic_qm9_multitask.sh
python experiments/qm9/run.py pair-probe --output-dir results/qm9/single_pair_diagnostics/new_run
```

This diagnostic reduces one residual interface from 32 to 31 fields, retaining
all other source features and operations. Defaults probe the embedding output,
the post-attention residual in block 2, and the final block output, across all
three task pairs. At each location, 1024 training molecules select the top three
cross-model field pairs by correlation, the cross-model pair minimizing balanced
relative reconstruction MSE, and the most correlated within-model pair in each
source. Duplicate choices are combined; all selected interventions are evaluated
on the same 2048 validation molecules. Reports include pair identities/shifts,
correlation, means, standard deviations, reconstruction errors, task MAEs, and
prediction deviations. The reported local RMS errors concern the two selected
fields; full-stream errors in JSON are diluted by untouched fields. Within-model
interventions must leave the other specialist's predictions unchanged, and every
variant is checked under all 24 rotations. This retains both source networks as
an explicit intervention and makes no deployment parameter or speedup claim.
By default only raw averaging is evaluated. To isolate the first post-attention
residual with untouched inputs and compare identical pairs with and without
training-only mean/scale correction:

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=pair-probe jobs/26_merge_platonic_qm9_multitask.sh --nodes middle/0 --modes raw both
```

This repeats all training-selected cross-model and within-model controls across
the three task pairs. It records downstream probe activation errors and asserts
that input, first normalization, and first attention activations remain unchanged
within floating-point tolerance. A repeated uncompressed probe records numerical
noise, and the check also bounds relative RMS differences against that control.
Raw selected-field reconstruction errors describe the matching candidates;
full-stream validation reconstruction errors describe the actual chosen mode.
Corrected maps use the affine diagnostic `T^-1 U M T`, with statistics shared over
group coordinates and estimated from training activations only. This is distinct
from the theorem's original linear maps. No label fitting or test evaluation is
performed.

The commands below retain the original aligned-native baseline for comparison.

```bash
sbatch jobs/26_merge_platonic_qm9_multitask.sh
sbatch jobs/27_evaluate_platonic_qm9_multitask.sh
```

Equivalent commands on an allocated GPU:

```bash
python experiments/qm9/run.py merge --output-dir results/qm9/multitask_merging/new_run
python experiments/qm9/run.py evaluate \
  --parent-run results/qm9/multitask_merging/job_28414380 \
  --output-dir results/qm9/multitask_evaluation/new_run
```

Merging compares seed-0 alpha/mu, alpha/gap, and mu/gap. Methods are raw averaging,
phase-blind ZipIt-style clustering, group-aware ZipIt-style clustering, and
group-aware matched averaging. The clustering is our complete-link greedy
implementation, with alpha=0.3 and beta=1.0. It compresses FFN hidden fields;
residual, LayerNorm, APE, attention-head, and rotary coordinates use their jointly
compatible restricted alignments. Their parameters are subsequently averaged:
equivariance does not imply equality to the wrapped nonlinear source operations.
Residual/attention coordinates are not subjected to unrestricted clustering.

Partial zipping shares the embedding/APE and the first 1 or 2 blocks; full backbone
zipping shares all 4 blocks. Remaining blocks and complete scalar readouts stay
task specific, with each property's original normalization. The shared prefix is
computed once. Calibration uses 1024 training molecules without target labels;
all predeclared variants are reported on full validation. This workflow does not
fit interfaces, output projections, or scalar calibration. Test data stay untouched.

Evaluation shows each original backbone with both existing frozen heads alongside
the merged models. Own-task predictions must reproduce each specialist; the other
column measures zero-shot head transfer. Heads use exactly the same weights and
coordinate conventions as the corresponding merge. A separate appendix records
literal scalar reuse across properties, whose different units/meanings prevent
interpreting off-diagonal numbers as native task accuracy. The goal is useful
performance on both tasks versus saved resources; beating the specialists is not
a requirement.

Reports include per-task MAE, error ratios, parameter counts, predictions, exact
indices, 24-rotation checks, and strict reload checks. Active parameter comparisons
exclude unused vector readouts on both sides. Self-contained `.pt` bundles use
`platonic-qm9-shared-prefix-v1`; `multitask_model.load_bundle(path)` loads them
without the original endpoint files. Existing bundles remain compatible.

## Checks and timing

```bash
python experiments/qm9/run.py check                 # all synthetic CPU checks
python experiments/qm9/run.py check training
python experiments/qm9/run.py check coordinates
python experiments/qm9/run.py check merging
python experiments/qm9/run.py check multitask
python experiments/qm9/run.py benchmark \
  --config configs/qm9/pilot.yaml --output-dir results/qm9/timing/new_run
```

Checks need no dataset download and do not modify trained checkpoints. Timing runs
one full training/validation epoch and reports projected duration with a margin;
its checkpoint is for timing only. The completed alpha runs took about 9h11m each.

## Completed diagnostic history

One-off experiment drivers and their launchers were removed from the active tree.
Their complete source/document snapshot and SHA256 manifest are preserved at
`results/qm9/code_archive/before_cleanup_20261021T135854Z.tar.gz` (and matching
`.json`). Original results, checkpoints, logs, figures, and reports are unchanged.

| Experiment | Saved result directory under `results/qm9/` |
|---|---|
| Initial same-task merge | `merging/job_28369773` |
| Component interventions and plots | `merge_diagnostics/job_28370158` |
| LayerNorm affine folding | `norm_folding/job_28370630` |
| Training-only scalar calibration | `output_calibration/job_28371457` |
| Single-FFN fitted interfaces | `ffn_transport/job_28373156` |
| Hidden rematching | `ffn_rematching/job_28374275` |
| Adapted-FFN clustering | `ffn_zipit/job_28374982` |
| Frozen-feature output reconstruction | `ffn_output_refit/job_28377429` |
| Property-pair partial/full merging | `multitask_merging/job_28414380` |
| Original-backbone / both-head evaluation | `multitask_evaluation/job_28420639` |

## Tracing the first Platonic input failure

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=input-probe jobs/26_merge_platonic_qm9_multitask.sh
python experiments/qm9/run.py input-probe --output-dir results/qm9/input_diagnostics/new_run
```

This reuses the exact checkpoints, training/validation indices, and the top
cross-correlation and minimum-reconstruction embedding pair from single-pair run
28433985. Each fixed pair is compressed in the atomic embedding alone, positional
encoding alone, or their sum. Four paired interventions use raw averaging,
mean correction, scale correction, or both. Fixed corrections use only training
activation statistics, shared across all group coordinates, and are undone in
each source's coordinates before downstream operations. This is an affine
extension `T^-1 U M T`, not the original linear zip family. Other fields and
source weights remain intact; there is no supervised fitting or test evaluation.
Normalization without averaging must reproduce the original prediction on the
probe, and raw sum projection must reproduce the previous validation result.
Every intervention checks all 24 rotations. JSON records input-component
statistics and source-relative activation errors through each norm, attention,
FFN, and residual on a fixed eight-molecule probe, alongside task MAEs over the
same 2048 validation molecules. The explicit two-source diagnostic makes no
compact-architecture or inference-saving claim. Results are written to
`results/qm9/input_diagnostics/job_<jobid>/`.

## Gradual compression at the first interface

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=width-sweep jobs/26_merge_platonic_qm9_multitask.sh
python experiments/qm9/run.py width-sweep --output-dir results/qm9/width_diagnostics/new_run
```

Each source has 16 regular fields, with 24 group coordinates each (384 scalar
channels). This sweep compresses their combined 32 fields to 31, 30, 28, 24,
and 16 fields, with a 32-field identity control. It uses the exact source
checkpoints, 1024 calibration and 2048 validation molecules from input probe
28603731. For each task pair, the first merge is that probe's training-selected
highest-correlation cross-source pair. Subsequent merges continue one local
complete-link path (alpha=0.3, beta=1.0, within-model merges allowed). Cluster
memberships and phases are identical for raw and mean/scale-corrected variants.
Every width is a snapshot of this same sequence; maps are not rematched by mode
or validation performance. Mean/scale statistics are fixed from source training
activations. Checks require 32-field predictions to reproduce the originals and
31-field predictions to reproduce the corresponding input-probe results.
Every variant checks all group rotations. Reports save all maps/statistics,
predictions, MAEs, reconstruction errors, and PNG/PDF compression curves.

Only the embedding-plus-position interface before block 1 is projected and
reconstructed. Both downstream networks remain untouched; a 16-field interface
is the original single-model width, not a claim that the entire two-model
computation has been compacted. Test data remain untouched. Results are written
to `results/qm9/width_diagnostics/job_<jobid>/`.

## First Transformer block, one interface at a time

```bash
sbatch --export=ALL,QM9_MERGE_COMMAND=block-probe jobs/26_merge_platonic_qm9_multitask.sh
python experiments/qm9/run.py block-probe --output-dir results/qm9/block_diagnostics/new_run
```

This reuses the validated input maps and data from width sweep 28619006, at 28
and 16 residual fields, with a 32-field lossless correctness control. The main
sequence adds projection at the input, post-attention residual, then block output.
Separate additions compress pre-GELU FFN features, post-GELU FFN features, the
first/second/both normalization outputs, or all interfaces. FFN width follows the
same fractional reduction: 128 -> 112 or 64 fields. Hidden matching uses source
pre-GELU training activations; the post-GELU alternative holds its memberships
and phases fixed and measures statistics at that alternative projection point.
Raw and corrected modes use identical maps. The default residual/norm maps hold
input memberships/phases fixed across block 1, with source moments measured at
each interface. A separate local-rematching control changes only post-attention
and block-output maps, keeping the input fixed. No labels or validation-based
map choices are used.

Original source normalizations and complete coupled attention/RoPE computations
are retained. Each optional norm-output projection is applied after its source
normalization. Affine reconstruction generally does not commute with GELU, so
source activations remain explicit; no shared-GELU simplification is assumed.
Different affine endpoint maps also require transformed residual skips; the
explicit source-coordinate computation implements these without claiming literal
identity skips in a native merged block. This is a reference diagnostic, not a
compact-Transformer or runtime-saving claim. Input-only rows must reproduce the
parent sweep, and full concatenation must reproduce the specialists. All variants
check every group rotation and report task MAEs, local projection error, and
probe activation error through the first block and unchanged suffix. Test data
remain untouched. Results go to `results/qm9/block_diagnostics/job_<jobid>/`.

The first-block probe uses symmetry tolerance `atol=1e-3, rtol=1e-5` per
prediction, and records absolute errors and error/tolerance ratios. This keeps
the numerical check meaningful for raw variants whose predictions can be large.

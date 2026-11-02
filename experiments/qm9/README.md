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

### Common evaluation and the three-way ZipIt comparison

QM9 properties are distinct regression targets, so joint class accuracy is not
defined. Report each property's native-unit MAE, an unweighted mean of the
MAE/specialist-MAE ratios, rotation error, and deployment cost separately. A
mean ratio of one matches the independent specialists; lower is better. A
single property's scalar prediction cannot be treated as a prediction of a
different physical quantity. Cross-backbone frozen-head transfer is a separate
diagnostic. The classification experiments instead report ZipIt's joint
accuracy, per-task average, and each task's accuracy, with raw-logit joint
accuracy distinguished from the official per-head-softmax evaluator.

All existing raw graph-merge depths are consolidated in
`results/qm9/zipit_evaluation/historical_graph_comparison.{md,csv,json}`.
Those historical runs contain phase-blind and group-aware field matching;
direct parameter averaging is not the original unconstrained ZipIt baseline.

Job **28665156** supplies the missing expanded scalar-channel comparison:

```bash
sbatch --time=02:00:00 --export=ALL,QM9_MERGE_COMMAND=compare-zipit \
  jobs/26_merge_platonic_qm9_multitask.sh
```

The three methods use identical intact source attention, LayerNorm, positional
operations and property heads, with projections at the same interfaces. The
unconstrained scalar control runs pinned official ZipIt matching on expanded
orientation/channel coordinates and retains its exact epsilon-normalized
coefficients. The phase-blind control groups whole fields at identity internal
alignment; the group-aware method searches right-regular alignments. All use
the existing QM9 Pearson estimator (the official precomputed-similarity API for
scalar matching), alpha 0.3, beta 1, shared residual matching, 1,024 training
calibration molecules, and the same 2,048 validation molecules. Prefix depths
are 1/2/3/4. No fitting or test data is used; no extra source seeds are launched.

The adapter has CPU scalar M/U and permuted-feature controls. The job additionally
checks its unprojected output against both specialists, verifies known-copy
scalar transport on each source, and compares whole-field projections against
the independently implemented absorbed graph. Known-copy transport does not
prove automatic matching quality. Outputs retain native MAEs, normalized mean
error, absolute and relative rotation errors, source-code/checkpoint hashes,
maps, indices and predictions under
`results/qm9/zipit_comparison/job_28665156/`. This is an expanded implementation
comparison; it retains both source computations and makes no compact-model or
speedup claim. The literal official graph runner does not support the Platonic
architecture.

### Equivariant orientation compression

The scalar-map audit found that most residual compression happened within a
source field, whereas our whole-field maps remove field identities. The
`orientation-probe` command tests a broader class of intertwiners at the same
scalar budget: average right cosets `{h, hq}` for a nonidentity order-two element
`q`. Each of the 32 source residual fields retains 12 coordinates, with the
induced action on cosets. All 24 group elements still act on this space.

```bash
python experiments/qm9/run.py check orientation
sbatch --time=00:45:00 --job-name=equi-mm-qm9-orientation \
  --export=ALL,QM9_MERGE_COMMAND=orientation-probe \
  jobs/26_merge_platonic_qm9_multitask.sh
```

Two choices are reported: a shared `q` and an independently chosen `q` for each
source field. Selection minimizes relative reconstruction MSE using the same
1,024 training calibration molecules as job 28665156. Pairings are tied across
all residual/middle nodes and selected separately for each FFN-hidden node.
Both methods halve scalar width at each projected interface. Prefix depths
1/2/3/4 use the exact earlier node schedule; additional interventions isolate
the input, first middle and first hidden interface, or project only residual
or hidden streams. Evaluation uses the same 2,048 validation molecules, all
24 rotations on the same probe, per-property MAE and normalized mean error.
The report includes the saved scalar, phase-blind and group-aware reference
rows, source/map provenance, actual-input reconstruction errors and predictions.

The synthetic check verifies M/U intertwining, `MU=I`, `U=pinv(M)`, all order-two
choices, independently selected field pairings and training selection recovery.
Runtime checks compare unprojected predictions against the saved specialists
and enforce rotation tolerances for every new intervention. Source attention,
normalization, positional operations and readouts remain intact in 24-frame
coordinates; averages are copied back before these operations. This is a
compression diagnostic with **no cross-source mixing**. It establishes neither
knowledge transfer nor a compact 12-frame transformer implementation, and
claims no parameter or execution savings. No fitting or test evaluation occurs.
Submitted as job **28667697**; results are written to
`results/qm9/orientation_diagnostics/job_28667697/`.
Completed in 3m40s with all 54 new variants and all rotation checks passing
(maximum absolute rotation error 8.58e-6). Per-field orientation compression
beats both whole-field methods on all 24 matched prefix/property comparisons,
but loses to unconstrained scalar ZipIt on all 24. Per-field selection improves
over the shared pairing on all matched new interventions. Input-only MAEs are
alpha 0.321948, mu 0.028886, gap 0.078698, versus specialists
0.107499/0.023791/0.058743. Isolated first post-attention residual compression
gives 0.745123/0.426444/0.293896; isolated first FFN-hidden compression gives
0.291782/0.062943/0.095527. Full four-block compression remains poor at
1.344057/1.076266/0.719425. Actual-input relative RMS reconstruction errors
rise from 1.6--2.2% at the input to 12.9--30.4% at the first post-attention
residual. These results demonstrate a less damaging admissible compression,
not successful model transfer or a compact deployment. Per-field outputs are
the same across task pairings, as expected without cross-source mixing.

### First post-attention subspace comparison

`subspace-probe` inserts exactly one projection at `middle/0`, the residual
immediately after the first attention operation. All methods select their maps
locally from that interface's natural source activations. The command reuses
job 28665156's exact checkpoints, 1,024 training calibration molecules and 2,048
validation molecules, and checks the independent outputs against its saved
predictions. Test data and target labels are not used for map selection.

```bash
python experiments/qm9/run.py check subspace
sbatch --time=00:45:00 --job-name=equi-mm-qm9-subspace \
  --export=ALL,QM9_MERGE_COMMAND=subspace-probe \
  jobs/26_merge_platonic_qm9_multitask.sh
```

All three task pairs are evaluated at scalar widths 672, 576 and 384 (from
768). Seven controls separate representation, clustering and objective choices:

- Original scalar ZipIt, phase-blind whole-field and group-aware whole-field
  matching use alpha .3, beta 1 and nested greedy paths. The unchanged official
  scalar matcher's intermediate states are observed with `r=.5`; changing its
  `r` also changes its inferred number of source models. Official coefficients,
  origin bookkeeping and merge decisions remain unchanged.
- Partial per-field coset compression chooses order-two pairings and which
  fields to compress by raw training reconstruction MSE. Remaining fields stay
  uncompressed. At width 384 every field has 12 coset coordinates.
- Equivariant PCA uses an explicit real Fourier decomposition of the proper
  octahedral group, derives multiplicity-space second moments, and allocates
  complete irreducible copies by exact dynamic programming at each scalar
  budget. This optimizes raw uncentered reconstruction MSE over invariant
  orthogonal subspaces, without cutting degenerate symmetry multiplets.
- Regular PCA uses the same method with multiplicities fixed to those of
  `width/24` regular fields. This isolates the fixed-representation restriction
  from the disjoint-cluster averaging restriction.
- Unconstrained PCA provides a reconstruction reference without a symmetry
  constraint. Its predictive performance is also reported, not assumed optimal.

PCA uses uncentered moments with no affine centering or source/field scaling.
Raw energy may favor larger-scale source activations; reports include source
errors separately. Maps are derived analytically from training activations;
there is no gradient optimization, fitted source weight or decoder refinement.
For PCA, `M=Q.T`, `U=Q` and the compressed action is `Q.T rho(g) Q`. Source
operations execute after decoding to original 24-frame coordinates, so no native
compressed-space nonlinearity/attention implementation is claimed. Dense map
buffers and both source networks remain stored and executed.

Checks cover the full real Fourier basis, all irrep and group composition laws,
M/U intertwining, exact ranks, repeated/zero spectra, energy agreement with an
independently computed Reynolds average, synthetic recovery of two independent
invariant signals, and nested scalar/coset budgets. Every actual map records
`MU-I`, projector idempotence and all 24 group commutators. All equivariant
variants enforce map and model rotation tolerances. A full-rank PCA control
must reproduce the independent source outputs. Results retain maps, calibration
activations, predictions, reconstruction errors, representation multiplicities,
source/code hashes, and both raw and source-normalized task MAEs under
`results/qm9/subspace_diagnostics/job_<jobid>/`. This is an interface diagnostic;
it makes no compact execution or parameter-saving claim.
Submitted as job **28712699**, with results under
`results/qm9/subspace_diagnostics/job_28712699/` (63 projected variants).
Completed in 4m03s; all 63 variants were evaluated. At width 384, flexible
equivariant PCA gives alpha/mu 0.108925/0.023823, alpha/gap
0.108314/0.058874, and mu/gap 0.023892/0.058977. Each property loses only
0.13--1.33% relative to its independent specialist at this interface, versus
scalar ZipIt's 0.363194/0.237967, 0.363194/0.162936 and
0.237212/0.163415 respectively. Flexible equivariant PCA's validation
reconstruction relative RMS is 0.58--1.05%, versus scalar ZipIt's 16.19--23.80%.
All nine flexible-PCA rotation checks pass (max absolute error 7.63e-6;
source-space group commutator at most 1.70e-8 in executed float32 maps).
The fixed regular-PCA control also strongly improves over whole-field merging,
but at width 384 increases alpha MAE by 43--67%, compared with 0.76--1.33%
for flexible PCA. Both allowing general feature combinations and choosing
representation multiplicities therefore merit further investigation. Saved
maps have rank 384 and nonzero cross-source projector blocks; full-rank source
recovery controls pass. This remains a single-interface validation diagnostic,
with intact source computations, not a compact merged-transformer result.

### Equivariant PCA through the first transformer block

`subspace-block` extends the successful single-interface PCA construction to
block zero. It reuses job 28712699's checkpoint hashes, exact train/validation
indices and saved post-attention maps. Other maps are fitted separately on
natural-source training activations at the exact intervention location:
block input, FFN pre-GELU hidden features, FFN post-GELU features and block
output. There is no fitting across GELU by assuming averaging commutes with it.

```bash
python experiments/qm9/run.py check subspace-block
sbatch --time=00:45:00 --job-name=equi-mm-qm9-subspace-block \
  --export=ALL,QM9_MERGE_COMMAND=subspace-block \
  jobs/26_merge_platonic_qm9_multitask.sh
```

Residual scalar budgets are 672/576/384 from 768. The FFN-hidden budgets retain
the same fractions: 2688/2304/1536 from 3072. All maps use the existing flexible
irreducible-copy PCA allocation, raw uncentered training moments and `U=M.T`.
The source-coordinate projections are equivariant, while compressed actions
and representation multiplicities may differ at each interface.

Ten profiles at each width and each task pair give 90 projected evaluations:
five isolated interfaces; input plus post-attention residual; input plus
post-attention plus pre-GELU hidden; all three residual boundaries; and the
full four-interface sequence with pre-GELU or post-GELU hidden compression.
The pre/post alternatives have independently fitted maps. Individually fitted
maps stay fixed in joint profiles, so the comparison tests accumulation of
compression error and changes in the activations reaching downstream maps.
No sequential recalibration or learned decoder refinement is performed.

Checks distinguish pre/post-GELU placement and verify explicit map dispatch,
the historical shared-map fallback, simultaneous identity recovery, and joint
PCA equivariance on a synthetic two-block model. The actual run checks every
map's exact width, pseudoinverse identities, projector idempotence and all
24 group commutators. Joint identity projections must preserve source outputs,
and every isolated post-attention variant must reproduce the saved parent
predictions. All 90 projected variants enforce rotation tolerances and verify
that exactly the declared nodes were projected.

Reports retain each task's MAE, deviation from source predictions, natural
training reconstruction and actual-input validation reconstruction at each
enabled node, representation allocations, hashes, indices, maps and predictions
under `results/qm9/subspace_block_diagnostics/job_<jobid>/`. The same 1,024
training calibration and 2,048 validation molecules are used, with no target
labels for fitting, no gradient optimization and no test evaluation. Both
source attention/normalization computations and later layers remain intact;
this is still a compression diagnostic with no compact deployment claim.
Submitted as job **28715427**; results are written to
`results/qm9/subspace_block_diagnostics/job_28715427/`.
Completed in 5m09s with all 90 variants and all rotation checks passing
(max absolute error 1.53e-5); all saved MAEs were independently recomputed.
The joint `full_pre` construction at residual width 576 (25% reduction, hidden
width 2304) gives alpha/mu 0.109374/0.023850, alpha/gap
0.109992/0.058819, and mu/gap 0.024211/0.058964. Each property's MAE rises by
at most 2.32%. At residual width 384 (50% reduction, hidden width 1536), the
same construction gives 0.126972/0.024594, 0.145698/0.059200 and
0.027207/0.060039: alpha increases 18--35.5%, mu 3.4--14.4%, gap 0.8--2.2%.
At half width, isolated input and pre-GELU hidden projections reconstruct to
relative RMS below 9e-7 and preserve source predictions to numerical precision.
Their joint inclusion adds negligible loss to the successful middle projection.
Adding the block-output projection accounts for most of the remaining
`full_pre` degradation. Post-GELU projections have much larger reconstruction
errors and are worse in the joint profiles; alpha/gap `full_post` at half width
is 0.203537/0.059408, versus `full_pre` 0.145698/0.059200. Expanded linear FFN
features can have low rank before GELU, so near-exact pre-GELU compression
should not be interpreted as an independent proof of task knowledge transfer.
Source recovery and parent-result controls pass. These are still interface
compression results with both source operations retained, not measured
parameter or runtime reductions.

### A real shared FFN in the first block

`shared-ffn` replaces both source FFNs in block zero with one actual equivariant
FFN. Their `linear1`, `linear2` and activation modules are deleted from the
candidate. Both source attention paths, LayerNorms and later blocks remain.
The shared FFN receives the concatenated source norm2 outputs (32 regular
fields), uses one GELU hidden layer of 64 regular fields / 1,536 coordinates,
and produces the 384-dimensional mixed-irrep PCA block-output representation.
The projected residual is added before decoding once into the source suffixes.

```bash
python experiments/qm9/run.py check shared-ffn
sbatch --time=00:45:00 --job-name=equi-mm-qm9-shared-ffn \
  --export=ALL,QM9_MERGE_COMMAND=shared-ffn \
  jobs/26_merge_platonic_qm9_multitask.sh
```

The reference is job 28715427's **single_output** profile, not `full_pre`:
only the block-output PCA interface is enabled. This isolates replacing the
FFNs from input/middle compression. Compact multiplicity matrices store the
fixed output projection and its transposed decoder with shared coefficients;
dense PCA matrices are not stored in the candidate. The learned output affine
map also uses one matrix per irrep multiplicity space and only an invariant
bias. The hidden layer remains regular, so ordinary GELU is equivariant there.

The first affine layer is initialized from regular-PCA source preactivation
directions, expressed in canonical group coordinates and absorbed into a single
native group convolution. Two stages are evaluated: constrained ridge output
least squares with hidden features fixed, then up to 1,000 AdamW steps fitting
only the new FFN. Reconstruction targets are projected source FFN updates, not
task labels. Early stopping uses 256 additional molecules from the training
split, disjoint from the 1,024 fitting molecules and prior PCA-map calibration.
No validation targets are used for fitting or selecting the candidate. The same
2,048 validation molecules are evaluated after selection; test data stay unused.

Synthetic controls cover compact projection/decoder equivalence to dense M/U,
induced group actions, native hidden initialization, real deletion of both
source FFNs, constrained fitting and gradients, model equivariance, parameter
reduction and strict standalone checkpoint reload. The real run checks the
compact reference against saved parent predictions, every model's rotations,
candidate reload, and bitwise unchanged non-FFN state after fitting. Saved
candidate bundles include all retained source parameters, the new FFN and fixed
interface coefficients; loading needs the software/configuration but no original
source checkpoints or PCA artifact files.

Reports include original specialists, the projected two-FFN teacher, ridge and
distilled candidates, native-unit MAE, deviation from projected-teacher
predictions, holdout fitting history, parameter and unique buffer bytes, bundle
bytes, and end-to-end two-task latency on the same first validation batch. All
interface buffers and Fourier constants count toward storage. Diagnostic
reconstruction bookkeeping is disabled during timing. Fewer hidden coordinates
do not guarantee a speedup or total storage reduction; both are measured. Outputs
are under `results/qm9/shared_ffn/job_<jobid>/`.
Submitted as job **28717614**; outputs are under
`results/qm9/shared_ffn/job_28717614/`.
Completed in 2m10s with all six standalone candidates, rotation and reload
checks passing. The distilled single FFN gives alpha/mu 0.363619/0.074486,
alpha/gap 0.494929/0.133005 and mu/gap 0.081546/0.118729. Corresponding
projected two-FFN references are 0.124230/0.024575, 0.143693/0.059074 and
0.027205/0.059918. Distillation improves all properties over output-only ridge,
but its held-out training FFN-update relative MSE remains 0.0569/0.2194/0.0867
(about 24--47% relative RMS). All pairs reached 1,000 updates; selected steps
were 900/950/1,000, so this pilot does not distinguish optimization, data and
hidden-capacity limits. The two original first FFNs are absent; all non-FFN
state stayed bitwise unchanged. Parameters fall 630,034 -> 605,394 (3.91%);
parameter-plus-buffer bytes fall 2,751,436 -> 2,692,236 (2.15%) versus the
independent two-source model. Measured end-to-end latency is 29.27--29.31 ms
versus 28.41--28.66 ms, about 2--3% slower in this single-batch pilot. The
projection result therefore does not yet transfer to a comparably accurate
single FFN: preserving preactivation information is distinct from preserving
the source GELU features under a changed hidden basis. All 12 saved evaluation
MAEs were independently verified.

To audit greedy matching separately from group alignment and model construction:

```bash
sbatch --time=01:00:00 --export=ALL,QM9_MERGE_COMMAND=matcher-audit jobs/26_merge_platonic_qm9_multitask.sh
```

This compares the existing matcher with unchanged official ZipIt functions from
revision `1b6ca40ba7fa6203b3bb5511d404f756d3274372` in `.deps/ZipIt`.
Both receive the exact same float32 correlation matrices from 1024 training
molecules, with group shifts disabled. Official `cossim` input bypasses its
covariance conversion, isolating the greedy algorithm from statistical choices.
The default audit covers all three task pairs, beta 0.125 and 1, the first block's
input, post-attention residual, pre/post-GELU hidden features and output, plus
the residual score averaged across all blocks. No validation predictions or
parameter fitting are performed. Outputs in `results/qm9/matcher_audit/job_ID/`
include both decision traces, the first differing pair and its scores under both
algorithms, final partitions, exact score matrices and provenance. Synthetic
duplicate, disabled-phase equivalence and repeated-cluster controls run first.
This diagnostic does not modify production matching or establish merge accuracy.
Audit job **28632155** completed all 36 cases in 2 minutes 5 seconds. All 18
beta-1 cases have identical decisions and final partitions. All 18 beta-0.125
cases differ in decisions and final partitions; each first discrepancy is a
merge permitted by the custom matcher but masked by the official origin budget.
For example, alpha/mu at `residual/0` first differs at step 13: a singleton joins
a mixed-source cluster despite the exhausted official origin budget. The
synthetic repeated-cluster fixture also exposes a score-penalty discrepancy,
but that did not change decisions on the 18 real beta-1 matrices tested.
Thus this audit does not explain the earlier beta-1 transformer performance
losses. It compares greedy matching on identical matrices with phases disabled,
not covariance estimation, nonidentity alignment, parameter absorption or
prediction quality. Full traces are saved by the job.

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

# Research plan and interpretation of the brief

The [project brief](../EQUIVARIANT_MERGING_BRIEF.md) defines the intended scope.
Implementation proceeds on `main`: small native C4 CNN, structured compression,
residual CNN, then potentially Platonic Transformers. On 2026-11-02 the user
prioritized separate-task MNIST merging within the small-CNN stage; that
comparison is now complete (see the project status). Existing
experiments are preserved. No large training sweep belongs to the first stage.

## Current decision after the reconstruction depth sweep

Latest extension (2026-11-06): after the successful five-pair residual depth
comparisons, the user authorized preparing CIFAR-10 on the same six-block C4
architecture, plus scalar ZipIt with the same reconstruction-fitting step.
The standalone benchmark compares one/two/six shared blocks, fixed output
matching, original scalar, fitted scalar, regular equal and regular full fit.
Five independently initialized disjoint-task pairs are configured. The pinned
author CIFAR SGD/preprocessing recipe has been inspected and the deliberate
small-model/33×33/task changes documented. No Slurm jobs submitted; timing
and pilot convergence precede the remaining eight sources. See the
[CIFAR protocol](cifar10-residual.md). Earlier decisions below are retained
as context, not the current pending stage.

The C4 Fashion-MNIST study is now complete: useful shallow merging transfers,
with mixed/regular means 69.15/67.13% versus scalar 64.92%, while preserving
equivariance. Seed-wise gains vary and deeper sharing remains lossy. The user
has authorized the next controlled group change to D4 on the same data/model,
before introducing residual connections. See [the D4 protocol](fashion-d4.md).
The current method and differences from earlier work are explained in
[the meeting notes](orbit-merging-explained.md).

Five disjoint-digit source pairs now support useful partial merging with
equivariance preserved and aggregate accuracy close to the official scalar
control. Regular reconstruction matching obtains 83.19/62.25/45.91% task mean
at 2/4/6 shared convolutions, versus scalar 84.80/59.77/40.80%. Mixed-orbit
matching obtains 83.79/59.24/44.53%. This is neither statistical equivalence
nor near-source retention at full sharing. The selected development pair is
included in these means; independent validation is the next priority.

The two reconstruction variants use the same Ward-style standardized
reconstruction objective and target scalar width. Both preserve group-closed
coordinate partitions, with exact averaging/copy maps and the induced output
action. Regular-only restricts output orbits to size four; mixed permits sizes
one/two/four. Actual orbit-compatible BN and ReLU complete the equivariance
construction. This is a new selection rule using ZipIt's affine merge formula,
not an unchanged official matcher with a legality mask. A scalar Ward control
would help isolate the objective from the symmetry restriction.

Recommended next validation: **C4-augmented Fashion-MNIST, same small CNN**,
disjoint class IDs 0–4/5–9, five independently initialized source pairs and
2/4/6 shared convolutions. Freeze both reconstruction rules and the scalar
baseline conditions before observing merge results. Preserve balanced
training-only calibration, common BN reset, both task accuracies, task-aware
mean, joint prediction, symmetry, per-class errors, and resource accounting.
Check specialist convergence before merging. After locking the protocol,
evaluate every frozen condition on untouched test data without selecting a
winner there. The user authorized this benchmark on 2026-11-03; the pipeline is now implemented.
See [the frozen Fashion-MNIST protocol and submission record](fashion-cnn.md).

Fashion-MNIST changes the data while holding architecture/group fixed; it
does not validate residual or non-abelian architectures. The source dataset
and citation are verified against the
[author repository](https://github.com/zalandoresearch/fashion-mnist) and
[paper](https://arxiv.org/abs/1708.07747). Quarter-turn augmentation is our
benchmark construction. The loader now selects Fashion-MNIST explicitly; existing configs still default
to MNIST. Source config/protocol checks prevent mixing the two datasets.

An additional no-source-retraining diagnostic could fit each later map on
activations induced by the already merged prefix, comparing it with the
current independently fitted natural-source maps. This tests compounded
distribution shift; it is not an established explanation. A width sweep is a
separate test of the fixed half-width budget. Neither is launched here.

The updated local report opens with this plan, the map constructions linked
to the theorem, and the current five-pair findings. Historical planar results
and brainstorming are preserved in appendices; transformer-specific proposals
are marked deferred. See [local PDF](../overleaf/main.pdf) and
[main-text section](../overleaf/equivariant_merging_progress.tex). No connected
Overleaf session was available for synchronization.

## What carries over from the earlier work

There is no fundamental contradiction with the brief. These qualifications
prevent us from repeating earlier mistakes:

1. **Whole-field matching is a controlled restriction.** It is sufficient for
   regular-representation equivariance, but the theorem permits broader
   intertwiners. The transformer experiments found substantially better local
   compression with learned equivariant subspaces. We begin conservatively to
   verify native parameter transport, not because whole-field matching is
   necessary or necessarily optimal. Right-regular field alignments can follow
   once their action in the actual escnn basis has been verified.
2. **A symmetry guarantee is not a performance guarantee.** Plain averaging in
   a common steerable basis is already equivariant. Useful retention and actual
   sharing/parameter reductions are the experimental targets. Compression that
   still evaluates both source operators is labelled a diagnostic.
3. **A legal feature map need not preserve a nonlinear source function.** The
   exact-permutation controls propagate through convolution, normalization,
   activations, pooling and classifier. Dense compression requires additional
   reasoning; it cannot simply pass through ReLU/GELU or normalization.
4. **Our old custom greedy matcher is not universally the official matcher.**
   The QM9 audit found identical no-shift decisions on the observed beta=1
   field statistics, but differences at beta=0.125 and on valid synthetic
   examples. Spherical duplicate-recovery failures also exposed inactive
   calibration features. A future official control must retain its actual
   score updates, budget, epsilon and tie rules. Known legal duplicate recovery
   is separate from successful automatic lossy greedy recovery.

“Phase-blind whole-field ablation” names our restriction. There is no established
method called “field-wise ZipIt” to claim as a separate predecessor.

## Stage 1A: verify the native model and conservative baselines

Reuse the pinned tutorial adaptation, split, augmentation, training, checkpoint
and BN infrastructure. The active runner is
[`experiments/mnist/study.py`](../experiments/mnist/study.py).

- Two different seeds, the same C4 regular-field architecture and fixed labels.
- A short 512-image/two-epoch smoke first; a full-development-data convergence
  pilot only after reviewing it. Neither is an exact paper reproduction.
- Compare both sources, their mean-probability ensemble, corresponding-parameter
  averaging and one-to-one activation-Hungarian field alignment plus averaging.
- Collect post-activation correlations on identical training images, with
  matching spatial and orientation coordinates. Flatten the orientation axis
  into observations; do not average it out.
- Report original/averaged BN moments and training-only resets for all methods.
  Learned affine parameters remain fixed. Reset is forward-only calibration.
- Native escnn coefficients remain the source of truth. Whole-field
  permutations act on repeated equal-representation coefficient blocks. Verify
  the resulting expanded filters explicitly, plus the propagated source
  function, rather than inferring validity from divisible tensor dimensions.
- Save/reload every evaluated single model and test cache transitions. Compare
  hidden equivariance with each source's baseline, as well as output invariance.

The first runner intentionally does not include a lossy matcher or unrestricted
channel baseline. They are future, explicitly labelled conditions, not missing
results to fill using incompatible historical protocols.

## Stage 1B: structured compression

After Stage 1A gates pass and source convergence is adequate:

1. Fix a score and matcher protocol. Add within/across-source field clustering
   with explicit merge and unmerge maps. Check shapes, pseudoinverse convention
   and intertwining against saved representation matrices.
2. Derive coefficient transport for these linear combinations. Prove or measure
   closure in the sampled steerable basis. Reject non-negligible projection
   residuals; do not silently edit cached filters.
3. Compare phase-blind and right-regular-aligned whole-field variants with
   identical matching protocol and calibration data. Recover a known legal
   phase permutation before interpreting learned shifts.
4. Sweep one interface or prefix at a time; report source-width and intermediate
   widths, all retained suffix/head parameters, and actual backbone sharing.
5. Add an unrestricted exported-tensor control only with exact source-export
   checks and a clear output representation. Projection back into the escnn
   basis is a separate condition. Unsupported is preferable to invalid.
6. Expand to non-overlapping independent seed pairs after these gates. Inspect
   degenerate feature variances and selected pairs if recovery fails.

Do not assume a wider representation must remain copies of the original regular
field. If the conservative approach is too lossy, broader equivariant
compressions remain a research option, subject to nonlinear compatibility.

## Stage 2: residual architecture

On 2026-11-05 the user requested a grayscale residual setup on MNIST and
Fashion-MNIST, explicitly without job submission. The new author-block-based
six-block C4 source architecture, source configs and check/timing/training job
stages are prepared. Both default-width CPU preflights pass. The exact choices
and deviations from the full upstream WRN, as well as the still-unimplemented
residual compact merger, are documented in [the residual setup](residual-mnist-setup.md).
The user subsequently authorized training: GPU checks 28920043 gate timing
28920045, followed by CPU release 28920047, which sizes the wall limit and
submitted only four pilot sources as array 28920274. All completed 31 epochs;
task-aware own-task validation means are 97.96% MNIST and 94.80% Fashion.
The first residual adapter is now implemented and CPU-validated with
uncompressed/duplicate controls, literal skip transport and decoding before
suffix BN. Compare stem-only and stem plus one identity block, four map
methods, task-aware/joint accuracy and symmetry.
[First merge protocol](residual-first-merge.md). Replication remains unsubmitted.
The CIFAR plan below remains separate.

The author code and experiment entry script were inspected at fixed revisions;
see [the non-executable WRN plan](../configs/cifar10/wrn_c4_plan.json).
`Wide_ResNet(depth=10, widen_factor=1, dropout_rate=0, num_classes=10,
N=4, f=False, r=0)` is a proposed small supported architecture (depth is 6n+4).
The author's last stage explicitly uses `totrivial=True`; fixed C4 does not mean
every intermediate field is regular.

The model example is not a training pipeline. The separate
[author experiment repository](https://github.com/QUVA-Lab/e2cnn_experiments/tree/0c8f275be0361367c52d2d268471ac32f39fe3f3)
has the CIFAR scripts and an old e2cnn/Python/PyTorch environment. Inspect
`experiments/cifar_single.sh` and its dependencies before selecting optimizer,
augmentation, normalization and data splitting. Port those explicitly to escnn;
do not load e2cnn checkpoints as escnn state dictionaries. The controlled C4
configuration differs from the published larger/restricted configurations.

Residual additions require a single agreed feature action and coordinates on
both paths. Start with an exact propagated field permutation, then averaging,
then compression. Measure source discretization error at strided boundaries.
No WRN install, forward pass, CIFAR training or merging is claimed yet.

## Later stages and evaluation

The small-CNN stage already tests disjoint-digit specialists. After a working
residual study, extend this to CIFAR disjoint class specialists with separate
task heads. Report each source and every merged model on both
tasks; task-aware mean and joint class accuracy are distinct. Joint prediction
must document how scores from independently trained heads are calibrated.
For different datasets or label spaces, use task-aware metrics. Molecular
regression needs per-property errors and appropriate normalized summaries,
not classification joint accuracy.

Platonic attention remains a later extension. The unresolved step is a useful,
compact nonlinear operator, not merely an admissible linear projection.
An exact packed-source control, followed by gradual compression, should precede
any attempt to merge multiple transformer components simultaneously.

## Updating the record

Default classification comparison table: rows **Model A**, **Model B**,
**ZipIt**, **ZipIt + reconstruction fit**, **Equivariant ZipIt** in new
comparisons (the fitted scalar control was subsequently requested on
2026-11-06; historical tables remain intact); columns **FLOPs (G)**, **Joint (%)**,
**Task A (%)**, **Task B (%)**, **Avg (%)**, **Invariance error**. Use the
same completed seed-pair cohort in every row, mean +/- sample standard
deviation, a declared shared depth/matching rule and one frozen primary
equivariant variant (currently regular full fit). Report additional map
variants as ablations. Source rows are original selected specialists.
With the current five-class heads, opposite-task accuracy is 0% because the
head is absent; mark that explicitly. Do not fabricate a classifier by
relabeling the trained task's logits. Extra heads/linear probes trained on
additional labels form a separate diagnostic and must be labeled accordingly.
Invariance error is the existing valid-task-head probability MSE, distinct
from hidden feature-equivariance residuals. FLOPs use the same convolution/
matrix-product convention and count all readouts/maps actually evaluated.

Keep [PROJECT_STATUS.md](../PROJECT_STATUS.md) as the single navigation/status
page. Update it when a gate passes or a conclusion changes. Each experiment
writes JSON/CSV plus a short report, checkpoint hashes and actual protocol.
Use validation for development and lock choices before evaluating held-out test
data. Report unsuccessful seeds and scope limitations alongside positive results.

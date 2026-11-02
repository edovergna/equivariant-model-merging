# Research plan and interpretation of the brief

The [project brief](../EQUIVARIANT_MERGING_BRIEF.md) defines the intended scope.
Implementation proceeds on `main`: small native C4 CNN, structured compression,
residual CNN, then potentially Platonic Transformers. On 2026-11-02 the user
prioritized separate-task MNIST merging within the small-CNN stage; that
comparison is now complete (see the project status). Existing
experiments are preserved. No large training sweep belongs to the first stage.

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

Keep [PROJECT_STATUS.md](../PROJECT_STATUS.md) as the single navigation/status
page. Update it when a gate passes or a conclusion changes. Each experiment
writes JSON/CSV plus a short report, checkpoint hashes and actual protocol.
Use validation for development and lock choices before evaluating held-out test
data. Report unsuccessful seeds and scope limitations alongside positive results.

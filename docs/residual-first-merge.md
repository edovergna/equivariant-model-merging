# First C4 residual merge experiment

The first experiment reuses the completed specialist pair on each of MNIST
and Fashion-MNIST: task A classes 0–4, seed 0; task B classes 5–9, seed 10000.
The objective remains accuracy comparable to scalar ZipIt with equivariance
retained. No extra source training, head fitting or gradient optimization.
Only development validation is evaluated. This is one pair per dataset.

## Compared constructions

| Method | Matching / coefficients | Normalization |
|---|---|---|
| Scalar ZipIt | Unchanged pinned official matcher, alpha .3, beta 1 | Scalar BN at merged interfaces |
| Equal means | Existing mixed group-closed Ward partition; exact means/copies | BN tied over the induced permutation orbits |
| Half fit | Same Ward partition and output actions; anchored residual regression, strength .5 | Same BN affine initialization as equal means |
| Full fit | Same partition/actions; regression strength 1 | Same BN affine initialization as equal means |

Both structured fits retain relative ridge 1e-4. The change from equal means
is the existing fitted-map method, not a newly tuned residual-specific rule.
Scalar and Ward see exactly the same scalar correlation matrices; the greedy
selection algorithms and permitted partitions differ. Scalar uses an explicit
new preactivation residual adapter, not ZipIt's original postactivation ResNet
graph. Its convolution and BN arithmetic is checked against the pinned handlers.

Each method has two boundaries: **shared stem only**, then **shared stem plus
one complete identity residual block**. The latter physically replaces the two
source stems and two first blocks by one stem and one block. Five later blocks
and each original task head remain separate. No source prefix is retained in
these compressed models. The stem-only row uses the same stream map as its
first-block counterpart, so a new matching decision does not confound that
comparison. The two independent sources before and after the identical BN reset
are references, giving ten evaluation rows per dataset.

## Activations and maps

Calibration uses 1,024 balanced training images, disjoint from validation;
BN reset uses the first 4,096 images of the same deterministic balanced list.
Use all four exact C4 rotations, 512 common spatial observations per
batch/action and FP64 raw moments, as in the sequential-CNN protocol.

There are **two** matched interfaces, both measured in the natural source models:

1. **Stream:** output of `blocks.0.relu1`, after the first block's input BN/ReLU.
2. **Branch hidden:** output of `blocks.0.relu2`, before its second convolution.

Each source has 24 scalar coordinates at both interfaces. Concatenation has
48; the compressed maps have 24 rows. Their outputs may have smaller
permutation orbits, with an explicit full C4 action, rather than only six
regular fields. The stream map is reused at the stem output and the first
residual sum. This tie makes the identity path compatible. Selecting it from
input preactivation statistics does not optimize reconstruction of the sum;
that is a deliberate initial choice, recorded for later diagnostics.

Write the stream maps as M_s,U_s and branch maps as M_h,U_h. A source pair's
branch weights are combined as block-diagonal operators W_1^oplus,W_2^oplus.
The implemented weights and shortcut are

\[
 W_{\rm stem}^* = M_s\begin{bmatrix}W_{\rm stem}^A\\W_{\rm stem}^B\end{bmatrix},
 \quad W_1^*=M_hW_1^\oplus U_s,
 \quad W_2^*=M_sW_2^\oplus U_h,
 \quad K^*=M_sU_s.
\]

Both addends have the same stream coordinates. Keep the literal shortcut
K*, including the official matcher's epsilon coefficients. It is not replaced
by an identity assertion. Nonlinearities need only respect the assigned
permutation actions; these are lossy models, not exact reparameterizations.
The structured BN normalizes over each actual action orbit and spatial sites.
Its affine initialization uses the equal-mean maps even for fitted models.

At the shared boundary, **apply each source's decoder U_s before its retained
suffix's first BN/ReLU**. It cannot generally be absorbed into the next
convolution across those nonlinear operations. These explicit fixed 1x1 maps
and K* remain in FLOP and persistent-state accounting. They do not retain
source stem/first-block computations. Source tails retain their native
regular-orbit BN and projection shortcuts, including preactivated projections.

The maps intertwine the full group actions; convolution transport, compatible
BN/ReLU, the common action at addition and intertwining boundary decoding then
give an equivariant network, as required by the theorem. This gives no
predictive-performance guarantee. The scalar control has no assigned-action
guarantee; its reported hidden error uses the canonical regular action as a
diagnostic, not proof of the absence of every possible representation.

## Correctness gates and evaluation

Before independent-source comparisons, check:

- Full native-to-tensor exports for both trained specialists under all C4 actions.
- Uncompressed concatenated reconstruction at both boundaries, preserving both
  independent source functions.
- Oracle duplicate-model transport for both sources and boundaries.
- Automatic official greedy duplicate activation recovery separately; never
  count an oracle pass as an automatic-matching pass. Failure stops the run
  before independent-source comparisons and is saved in `checks.json`.
- Literal transported shortcut coefficients, suffix decoding before BN,
  training-time orbit BN axes, fitted-map equivariance and strict checkpoint reload.

The GPU integration gate uses 128 training calibration/reset images and 32
validation examples solely to exercise every construction. Its accuracies are
not experimental estimates. The full merge job rebuilds statistics from the
frozen 1,024-image calibration and performs the 4,096-image BN reset.

Full evaluation uses all 5,000 validation examples and four actions: own-task
A/B accuracies, their mean, joint accuracy using official per-head softmax+2,
raw-logit joint accuracy, probability-invariance MSE, shared hidden relative
RMS, strict reload, parameters, persistent state, fixed-map coefficients and
one-image convolution/matrix-product FLOPs. FLOPs exclude pointwise operations;
no latency speedup is claimed. Parameter counts refer to the exported tensor
models, with the similarly exported unmerged pair as reference, not native
steerable basis-coefficient counts. Both task heads remain intact.

Outputs per dataset: `results/stage2/residual_<dataset>_c4/merge_<run_tag>/`:
protocol, source hashes, calibration indices, statistics, maps, full output
actions, checks, checkpoints, prediction tensors, results and report. A separate
`check-merge_<run_tag>/` holds integration gates. Deeper compression and seed
replication remain unsubmitted.

## Submission — 2026-11-05

- GPU integration check array: **28921323**, indices 0/1 = MNIST/Fashion.
- Full comparison array: **28921324**, same indices, after successful completion
  of both checks, with invalid-dependency cancellation.
- Run tag: `20261105T130402Z`; at most two A100s per active stage, twenty-minute
  limits. No seed replication, retraining or deeper block sharing submitted.
- Receipt: `results/stage2/residual_merge_launch_20261105T130402Z/submission.json`.
  Slurm accepted both arrays with the existing low-budget warning.
- Implementation commit: `ab788d9`. CPU checks passed before submission; GPU
  checks and final validation metrics are pending.

# CIFAR paper campaign — 24 November 2026

Authorized parallel submission before shutdown at 08:00 CET on 25 November.
Artifacts: `results/paper_cifar_20261124/`; job IDs in `jobs.json`.

## Frozen scientific protocol

- Ordinary pinned ZipIt ResNet20×4: 4,654,149 learned parameters/source.
- C4 preactivation equivariant ResNet, fields 35/70/140: 4,603,209 (-1.09%).
- D4 preactivation equivariant ResNet, fields 25/50/100: 4,695,319 (+0.88%).
- All three architectures have 3/3/3 residual blocks; equivariant operators,
  preactivation layout, masking and group-pooled heads differ from ordinary.
- Five independent pairs per cohort, model seeds `(i,10000+i)`, tasks 0–4/5–9.
- Common 45k/5k training/development split, seed 20261001; no CIFAR test access.
- 200 SGD epochs, batch128, LR .1, momentum .9, decay .0005; LR ×.2 every60 epochs.
- Common crop/flip, centered 33×33 resize, normalization and uniform quarter-turn
  augmentation. Checkpoint chosen by identity-view own-task validation CE.
- Ordinary model therefore matches ZipIt's width/depth, not its main published
  CLIP objective or original 32×32 preprocessing. Do not compare published
  accuracy numbers as a controlled baseline.
- Primary joint accuracy: identity images, concatenate separately softmaxed task
  logits. Also save task accuracies, group-averaged scores, all-view predictions,
  output probability invariance, shared hidden equivariance and inference FLOPs.
- Diagnostic group C4 for ordinary/C4, D4 for D4. Ordinary hidden equivariance is
  not applicable (no prescribed hidden representation). Scalar merging on an
  equivariant source uses canonical regular actions as a diagnostic, no guarantee.
- Same deterministic 1024 calibration images; 4096 BN reset images. Calibration
  views: cohort group, C4 for ordinary. No hyperparameter sweep, ridge1e-4.
- Four methods for equivariant sources: official scalar ZipIt, scalar + fitting,
  regular mean/copy, regular + fitting. Two scalar methods for ordinary sources.
- Evaluate complete-block boundaries 3–9; prioritize 9,6,3 in submission order.
  Full merge retains no source nonlinear suffix. Partial models retain suffixes.
- Select partial depth by mean validation joint accuracy under at least25% FLOP
  savings versus the pair; one shared depth across replicates. No per-test winner.
- Report mean and sample SD across pairs, never silently exclude failed pairs.

## Execution and gates

Frozen source code `code/`; later merge code is separately frozen in `merge_code/`
and hashed, preserving the exact source-training implementation. Every cohort has
an uncompressed/oracle/partial recovery and source timing gate. C4/D4 gates also
exercise all four fitted/unfitted variants on a small nine-block model, strict
reload, symmetry and shortcut optimization.

Regular-only matching uses vectorized candidate evaluation in the merge snapshot.
It evaluates the same legal two-orbit identifications, right alignments, and Ward
score as exhaustive orbit matching. Tests compare complete partitions and loss
histories for C4 and D4 at multiple target widths. The mixed-orbit matcher is not
changed. The optimization avoids repeatedly enumerating group-equivalent pairs.

Identity shortcut channel maps whose off-diagonal entries are numerical roundoff
(max2e-6) become diagonal elementwise maps; diagonal factors, including official
ZipIt epsilon normalization, are retained. Every merged candidate checks logits
against its dense implementation over all probe actions before saving. Measured
FLOPs include conv/matmul, two FLOPs per MAC, excluding normalization/elementwise.
Checkpoint reload and structured hidden/output symmetry gates remain mandatory.

Training checkpoints include optimizer, epoch, history and RNG state for restart.
Matching saves each interface, and evaluation saves each method separately.
D8 is not submitted: 45-degree spatial interpolation and the generalized group
implementation need a separate validation campaign before scientific use.

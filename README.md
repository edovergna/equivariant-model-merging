# Equivariant Model Merging

We investigate merging equivariant networks, increasing architectural complexity
one verified component at a time. The project specification is
[EQUIVARIANT_MERGING_BRIEF.md](EQUIVARIANT_MERGING_BRIEF.md); the current findings,
open problems and stage gates live in [PROJECT_STATUS.md](PROJECT_STATUS.md).

Next setting: CIFAR-10 with the same six-block
C4 residual CNN, five disjoint-task source pairs and one/two/six-block
sharing. The comparison adds **scalar ZipIt + reconstruction fit**, keeping
the original scalar clusters and the same fitting objective/ridge as the
equivariant method. [Configuration, training choices and job stages](docs/cifar10-residual.md).
The first two pairs (four specialists) are submitted: checks `28943796`,
timing `28943797`, training `28943800` after both gates. The first pair is now
trained (own-task validation 91.32%/94.96%); merging at one/two/six blocks is
complete: GPU gate `28944366` then comparison `28944367` both passed.
One-pair regular full task means are **91.92/90.28/43.58%** at one/two/six
blocks, versus scalar **89.93/87.08/58.67%** and fitted scalar
**92.13/90.98/69.34%**. Partial sharing is close to fitted scalar while
retaining invariance (~1e-13); full sharing is worse on this CIFAR pair.
These are development-validation results, not a seed aggregate. Sources for
replicates 2–4 and second-pair merging remain unsubmitted.
Frozen-map loss localization also completed (`28944907/28944908`): the
first large regular drop is block 3 (90.28→82.96%), while the largest is
block 6 (67.08→43.22%). Keeping separate final BN/ReLU gives 43.22% versus
43.58% shared, so final-readout sharing does not explain the collapse.
Source-forced feature diagnostics point to block 6 first BN/ReLU as a local
mismatch to investigate; causal repair remains untested.
The matched fitted-matcher comparison is submitted for five MNIST, five
Fashion-MNIST and two CIFAR-10 residual source pairs, sharing 1/2/6 blocks:
unconstrained Ward fit versus equivariant Ward fit versus official ZipIt fit,
plus unfitted ZipIt. Calibration and normalization procedures are matched;
the necessary orbit tying is explicitly documented.
[Protocol and execution](docs/matched-residual-comparison.md).
Gate/full/summary jobs **29016007/29016008/29016011** all completed.
With fitting matched, partial structured means are close to scalar controls
on MNIST/CIFAR and higher on Fashion, with sizeable seed variability. Full
CIFAR remains weaker (50.15% versus 69.15% official fit; common BN correction
55.81% versus 69.13%). Structured invariance remains about 1e-12. All 216
prediction rows and 504 fitted maps independently verify; detailed tables
and paired comparisons are in the protocol/results report.
The authorized next extension fills depths 3/4/5 on all twelve pairs using
the cached maps and coefficients. A separate [capacity proposal](docs/residual-capacity-plan.md)
isolates width from depth: our current model has six residual blocks
(14 main-path layers), while ZipIt's CIFAR model uses nine blocks and wider
features. The capacity proposal precedes the subsequent training request below.
The subsequent request authorizes **two CIFAR pairs with shared CLIP text
targets and two with doubled width**: eight new specialists. Both keep six
blocks and the current SGD/data recipe; text targets use a 512D invariant
head, wider models keep five-class logits. CPU checks and all 33 residual
tests pass. [Source variant protocol](docs/cifar10-source-variants.md).
Submitted GPU checks **29024351**, timing **29024354**, then eight-source
training **29024355** on success; 200 epochs/source, at most two A100s.
Training/timing results pending.
The subsequent merge request is implemented for both cohorts at all six
depths. CLIP sources are complete; wide training is still in progress.
[Prototype-aware merge protocol](docs/cifar10-variant-merging.md).
Submitted checks/comparisons/summaries **29031894/29031895/29031896**,
waiting for remaining source training before GPU execution.
Depth gate/full/summary jobs **29020346/29020347/29020350** are submitted;
results pending.

The isolated BN1 intervention has now completed (`28997522/28997523`):
diagonal/full affine transport improves local feature reconstruction but
reduces regular-full task mean from **43.58% to 37.90/37.16%**. Both scalar
controls also worsen. Thus this is not a standalone accuracy fix; downstream
adaptation and nonlinear compatibility remain open. All frozen-state,
affine-target, prediction and symmetry checks pass.
The next authorized control selectively recalibrates block-six BN2 and final
BN moments, sequentially on training images/four rotations, for every saved
condition and matched baseline. Learned coefficients and upstream state stay
fixed. [Protocol](docs/cifar10-residual.md#selective-downstream-calibration).
Gate/full jobs **29000062/29000063** completed: full transport plus selective
calibration raises regular-full Avg to **53.02%**, versus **43.56%** for the
matched recalibrated baseline; invariance **1.19e-12**. Plain/fitted scalar
controls with that same correction score **57.88/70.78%**. One validation
pair; all twelve rows and frozen-state checks independently verify.

The C4 residual-CNN pilot is complete: four specialists trained for 31 epochs
each. Unmerged task-aware validation means are **97.96% on MNIST** and
**94.80% on Fashion-MNIST**. Each run took about 4½ minutes. The first
residual merge adapter is implemented: stem-only and stem plus one identity
block, scalar ZipIt versus equivariant equal/half/full maps.
GPU checks and comparison arrays **28921323/28921324 completed**. Full-fit
stem task means: 96.36% MNIST / 91.64% Fashion. Sharing the first block causes
large losses for all methods; structured symmetry remains at numerical precision.
The full official graph audit now checks transport parity; a controlled
input/output stream-matching comparison keeps branch-hidden maps frozen.
GPU arrays **28924135/28924137 completed**, reproducing all original input
controls. Output-based matching improves scalar block merges but gives mixed
or worse equivariant results and worsens every stem-only row; it is not a
general fix. Structured symmetry remains numerical.
The preferred follow-up now keeps six canonical regular C4 fields at both
shared interfaces, while permitting dense fitted group-convolution blocks in M.
Mixed orbits remain an ablation; source training and widths stay fixed.
GPU checks **28925978** and full comparison **28925980** completed: regular
full-fit output-matched block means are 72.82% MNIST / 74.36% Fashion, versus
scalar 64.24% / 67.74%, with symmetry retained. Five-pair replication on both
datasets completed (integration **28927320**, training **28927321**, comparison
**28927322**). Output-matched regular full fit shares the stem and first block
at **73.96 +/- 8.02% MNIST / 66.04 +/- 8.46% Fashion**, versus scalar
**62.44 +/- 9.10% / 52.43 +/- 11.09%**, with a higher task mean on all ten
pairs and equivariance retained. Input-matched stem-only regular full fit
scores 96.36% / 91.24%. Five pairs, validation only; full tables below.
[First residual merge protocol](docs/residual-first-merge.md).
The next tested depth extends sharing through both identity blocks of stage 1,
retaining six regular C4 fields at the stream and both branch interfaces.
It reuses the ten trained pairs and earlier depths; source training stays fixed.
GPU checks **28939294** and ten-pair comparison **28939295** completed, tag
`20261106T093708Z`. Output-matched regular full fit scores 66.11% MNIST /
57.86% Fashion task mean, joint 47.88% / 40.21%; scalar task means
47.93% / 47.77%, joint 31.65% / 30.78%. Regular full fit scores higher on
all ten pairs while retaining symmetry; sharing the second block lowers
accuracy relative to one block and saves 12.04% FLOPs versus both sources.
See [the architecture/training choices and remaining merge-adapter work](docs/residual-mnist-setup.md).

Full-backbone merging completed: all six blocks, both projections and
final normalization shared once, with only linear task readouts. Regular
widths retain 6/12/24 C4 fields. GPU checks **28941339** and ten-pair full
comparison **28941340** completed, tag `20261106T105402Z`. Across five pairs,
output-matched Equivariant ZipIt (regular full fit) scores Avg/Joint
35.72/21.92% MNIST and 39.50/23.89% Fashion; scalar ZipIt 30.27/17.28% and
27.96/14.35%. Invariance is retained (mean errors ~1e-12 versus scalar ~0.18),
with 391,294 expanded parameters and 137.10M FLOPs (48.44% below both sources).
Full sharing loses substantially more accuracy than partial sharing. All
140 new prediction rows and structural/recovery gates verify. No source
training or head refitting. [Full merge protocol](docs/residual-first-merge.md#full-backbone-merge-all-six-blocks-and-final-normalization).

The frozen fitted-map transfer to existing C4 MNIST, C4 Fashion-MNIST and
spherical SO(3) CNN checkpoints is complete, with no source retraining.
See [the transfer design and outputs](docs/fitted-map-transfer.md).
Completed transfer: C4 MNIST improves from 83.79% equal means to 91.18/92.09%
half/full fit over five pairs. Spherical two-stage equal/half/full gives
94.46/95.40/93.81% over two pairs, without a consistent fitted advantage.
C4 Fashion improves from 69.15% equal means to 80.74/82.88% half/full fit;
both fits improve every seed pair and each task across all planar settings.

## Latest: fitted equivariant maps, 15 D4 pairs

At two shared convolutions, fitting dense equivariant decoder maps improves
task-aware validation accuracy from 72.70 +/- 7.01% (equal-average mixed
maps) to 80.97 +/- 3.72% (half fit) and 83.59 +/- 3.02% (full fit).
Both fitted variants improve all fifteen pairs and both tasks on every pair.
Original scalar ZipIt gives 72.53 +/- 5.09%, scalar Ward 75.16 +/- 4.51%.
Output representations, widths and BN affine initialization are fixed;
equivariance is preserved. All 90 comparison prediction rows were independently
verified and all fifteen equal-average controls reproduce exactly.
See [the design and completed findings](docs/fitted-equivariant-maps.md).

## Completed validation: scalar Ward and 15 independent D4 pairs

The scalar reconstruction control and ten additional D4 Fashion-MNIST pairs
are complete. At two shared convolutions, all-15-pair task means are official
scalar ZipIt 72.53%, scalar Ward 75.16%, regular Ward 66.25%, mixed Ward 72.70%.
Mixed retains equivariance, but the initial mean advantage over official ZipIt
did not replicate on the ten new pairs (72.38% versus 73.89%). The paired
all-pair difference is +0.17 points, 95% CI [-4.86, +5.20].
See [the full findings and fixed design](docs/d4-confirmation.md).
Outputs use `summary_control_5pairs/` and `summary_15pairs/` under the existing
D4 root; original five-pair results and timing measurements remain unchanged.

## Initial five-pair results: D4 Fashion-MNIST

The current reconstruction matcher and shared-network adapter now support
all D4 rotations/reflections. The authorized study keeps the Fashion-MNIST
class split, five source pairs and 2/4/6 sharing depths, matching C4 scalar
convolution widths. All jobs completed: mixed reconstruction reaches
73.33 +/- 4.67% at depth two versus scalar 69.81 +/- 5.97%, winning 4/5 pairs.
All 120 duplicate checks pass and symmetry is retained. GPU timing reveals
that the current shallow mixed implementation is slower than the equivalent
exported unmerged pair despite fewer convolution FLOPs.
See [the protocol](docs/fashion-d4.md) and
[the detailed method explanation](docs/orbit-merging-explained.md).

## Completed: C4 Fashion-MNIST validation

The completed experiment freezes the MNIST matching rules and changes the data to
Fashion-MNIST: disjoint class IDs 0–4/5–9, ten independently trained sources,
five pairs and 2/4/6 shared convolutions. The same scalar and equivariant
controls, calibration, BN policy and evaluation are retained. See
[the frozen protocol](docs/fashion-cnn.md) and [jobs](jobs/README.md).
At two shared convolutions, scalar/regular/mixed task means are
64.92/67.13/69.15%, with equivariance retained by reconstruction variants.
The mixed average improvement is seed-dependent (2/5 wins), and deeper
sharing remains lossy. All 120 official duplicate fixtures passed on trained
sources. Outputs use `results/stage1/fashion_c4/`; the joined table is
`summary/comparison.md` there.

## Completed experiment: separate-task MNIST C4 CNNs

The five-pair disjoint-task experiment is complete: digits 0–4 and 5–9,
independent initializations, and 2/4/6 shared convolutions. With two shared
convolutions and beta=1, group-aware merging reaches **80.56 +/- 9.53%** mean
task accuracy versus **84.80 +/- 3.26%** for the official scalar-matcher
baseline. The initial single-pair advantage did not replicate. Group-coordinate
alignment helps over the phase-blind whole-field control, while deeper sharing
remains substantially lossy. See
[the findings and reproduction commands](docs/disjoint-cnn-findings.md).
The complete five-pair report is saved in
`results/stage1/disjoint_c4/merging_5pairs/`.

The reconstruction-based follow-up has now been replicated on all five pairs:
regular fields reach 83.19 +/- 3.08% and mixed orbits reach 83.79 +/- 4.90%,
while preserving equivariance. The completed four/six-convolution sweep gives
regular reconstruction 62.25/45.91% and mixed reconstruction 59.24/44.53%,
versus scalar 59.77/40.80%. See the
[constraint audit and experiment](docs/weak-pair-constraints.md).

## Foundation: a small same-task C4 CNN

Start with two differently seeded, same-task MNIST models and native escnn
checkpoints. The first comparison contains both sources, a probability ensemble,
plain parameter averaging, and activation-based whole-field permutation alignment
followed by averaging. These are foundations for a later structured ZipIt merge.
No gradient updates are used during merging.

The six-block model is adapted from the author's pinned escnn tutorial. Hidden
features are regular C4 fields; group pooling precedes the invariant classifier.
The controlled task uses ordinary MNIST with exact quarter-turn augmentation,
not the tutorial's arbitrary-angle rotated-MNIST benchmark. See
[upstream provenance and all adaptations](third_party/escnn/README.md).

## Environment

Keep the existing `equi-mm` environment. For a fresh installation:

```bash
conda env create -f environment.yml
conda activate equi-mm
python scripts/setup_environment.py
```

Install a compatible CUDA torch/torchvision pair first if needed; setup preserves
an existing compatible pair. Dependencies include `escnn==1.0.11` and a pinned,
unmodified lie-learn checkout. The optional `py3nj` backend is unused for C4/D4;
its missing-dependency warning is expected. Do not install molecular or spherical
dependencies into this planar environment.

## Run the first experiment

From the repository root:

```bash
python -m unittest discover -s tests -v
python -m experiments.mnist.study run \
  --config configs/mnist/stage1_smoke.json \
  --output-dir results/stage1/smoke --device auto --download
```

This trains seeds 0 and 1 for two epochs on 512 training images, evaluates 128
validation images under all four C4 actions, and writes the comparison. It tests
execution and correctness, not convergence or accuracy. For cluster execution,
see [jobs/README.md](jobs/README.md).
The completed CPU smoke is recorded in [the verification note](docs/stage1-smoke.md).

Training and merging can also be run separately with the same arguments:

```bash
python -m experiments.mnist.study train --output-dir results/stage1/smoke --device auto
python -m experiments.mnist.study merge --output-dir results/stage1/smoke --device auto
```

Completed training runs are retained; incomplete training runs and existing
merge directories are never silently overwritten. Choose a new output directory
when changing the protocol. The longer `configs/mnist/stage1_pilot.json` uses
quarter-width fields and the tutorial optimizer settings with the full 55k/5k
development split. It is a proposed convergence pilot, not a completed result.

## Outputs and guarantees

Under the chosen output directory:

- `training/`: immutable split indices, source configuration, training curves,
  best/last native checkpoints and completion markers.
- `merging/report.md`, `results.csv`, `results.json`: source/ensemble/merge
  accuracy, changes from source mean, parameter counts, sharing, calibration
  sizes, runtime and output invariance. Raw BN moments and training-only BN
  resets are reported separately for every baseline.
- `merging/protocol.json`, `matching.json`, `correlations.pt`: source hashes,
  actual representation matrices/slices, exact calibration indices, pinned
  upstream provenance, permutations and matching statistics.
- `merging/checks.json`: known and selected legal permutation recovery,
  expanded-filter transport, intertwining, exact self-average and strict
  save/reload with train/eval cache transitions. Hidden-feature equivariance
  at every convolution block is recorded in `results.json` on a training probe.

The alignment score is post-activation Pearson correlation with corresponding
images, orientation components and spatial locations flattened together.
Hungarian matching pairs whole fields across sources; it does not average away
the orientation axis. Convolution coefficients are transported only between
identical representation/basis blocks, and their expanded filters are checked.
This is a conservative permutation baseline, not the official ZipIt matcher.
No test data is used by the study; use validation while developing the method.

## Increasing complexity

| Stage | New problem | Status |
|---|---|---|
| Small C4 CNN | Native coefficient transport, BN, exact permutations and averaging | Active; short CPU end-to-end run verified |
| Structured CNN compression | Within/across-source matching, right-regular alignment, depth/width tradeoffs | Next, after reviewing the baseline |
| C4 Wide ResNet / CIFAR-10 | Residual coordinate constraints and regular-to-trivial readout | Source inspected; [plan](configs/cifar10/wrn_c4_plan.json), execution gated |
| Separate classification tasks | Separate heads, task-aware and joint evaluation, multiple seed pairs | Later |
| Platonic Transformers | Normalization, attention, nonlinear compression, actual cost savings | Deferred; previous diagnostics preserved |

Whole-field maps are sufficient, not necessary, for equivariance. Prior
transformer results make this restriction a hypothesis to test, not a universal
design requirement. See the [plan and qualifications](docs/research-plan.md).

## Previous research

Existing experiments, checkpoints, results, manuscript and Slurm jobs retain
their paths. No history has been rewritten. The pre-reset research is also
preserved on `mnist-escnn` at `c5a3839`. It remains evidence, not the active recipe:

- [Earlier planar workflows](docs/legacy-mnist-workflows.md) and [job catalog](docs/legacy-jobs.md).
- [Spherical MNIST](experiments/spherical_mnist/README.md).
- [QM9 / Platonic Transformers](experiments/qm9/README.md).
- [Official ZipIt provenance and audit limitations](patches/zipit/README.md).

The original `main.py` commands remain available for these historical protocols.
The focused new workflow is `python -m experiments.mnist.study`.

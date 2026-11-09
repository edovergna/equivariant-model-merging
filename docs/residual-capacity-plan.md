# Residual capacity ablation proposal

Discussion requested 2026-11-09. This is a proposed additional setting,
separate from the authorized frozen-map depths 3/4/5. Architecture instances
were inspected on CPU; no capacity-source training is submitted here.
The subsequent request authorizes two CIFAR pairs at doubled width and two
at current width with CLIP targets. Execution is documented separately in
[the source-variant protocol](cifar10-source-variants.md); the proposal below
records the reasoning and measured architecture sizes before that request.

## Depth and width conventions

The current model has **six residual blocks**, two per stage, with two
convolutions per branch. Its main path has 12 branch convolutions plus one
stem convolution and one classifier: conventional main-path depth 14.
There are also two projection convolutions, omitted from this depth
convention, as in standard CIFAR ResNet naming. Six blocks are not six
convolutional layers.

The pinned official ZipIt `resnet20` uses three blocks per stage, nine total,
with 19 main-path convolutions plus a classifier. Its CIFAR-10 split-task
configuration is **ResNet-20 x4**, yielding 64/128/256 scalar channels.
Our channels are 24/48/96. Thus the paper's model is both deeper and wider.
Official sources, pinned at `1b6ca40ba7fa6203b3bb5511d404f756d3274372`:

- [CIFAR split-task config](https://github.com/gstoica27/ZipIt/blob/1b6ca40ba7fa6203b3bb5511d404f756d3274372/configs/cifar5_resnet20.py)
- [ResNet implementation](https://github.com/gstoica27/ZipIt/blob/1b6ca40ba7fa6203b3bb5511d404f756d3274372/models/resnets.py)
- [Paper, Model Scale and Appendix D](https://arxiv.org/html/2305.03053v2)

Our architecture remains the author-style C4 **preactivation** residual
model with a 5x5 stem, orbit normalization and invariant group readout.
ZipIt's inspected ResNet is postactivation with a 3x3 stem and different
projection treatment. A nine-block version of ours is a 20-layer analogue,
not the exact paper architecture.

The paper's model-scale analysis on CIFAR-100 reports improved merging as
width increases. This supports testing capacity as a hypothesis. Its main
CIFAR results use a CLIP-style output objective; Appendix D also reports
poor full merging with cross-entropy. Our five-class CE heads are another
important difference. Extra width alone is not established as a cure for
our full-depth loss.

## Measured native sizes

CPU-built RGB33, five-class C4 sources, excluding fixed mask/non-trainable
parameters. These are native trainable steerable coefficients, not expanded
dense tensor state sizes. Every regular field still has four coordinates.

| Setting | Blocks per stage | Regular fields | Scalar channels | Main-path depth | Trainable parameters | Ratio |
|---|---|---|---|---:|---:|---:|
| Current | 2/2/2 | 6/12/24 | 24/48/96 | 14 | 87,539 | 1.00 |
| Width x2 | 2/2/2 | 12/24/48 | 48/96/192 | 14 | 348,449 | 3.98 |
| Nine blocks | 3/3/3 | 6/12/24 | 24/48/96 | 20 | 136,091 | 1.55 |
| Nine blocks, width x2 | 3/3/3 | 12/24/48 | 48/96/192 | 20 | 542,321 | 6.20 |

Measured audit: `results/residual_capacity_proposal_20261109/architecture_audit.json`.
The fixed 33x33 mask has 1,089 non-trainable entries and is excluded from
every trainable count. Equal scalar widths would not imply equal trainable
parameter counts between a steerable model and an unconstrained ResNet.

## Recommended first experiment

**Double width while holding the six-block architecture fixed**, initially
on CIFAR-10 with the same two seed-pair IDs, task split, preprocessing,
200-epoch SGD recipe and validation checkpoint rule as the current sources.
This would need four new specialists. Keep CE/five-class heads, C4 action
and 50% concatenated-width compression fixed. Stage-three compression then
becomes 384→192 coordinates rather than 192→96; it still halves the pair.

The question is whether extra features reduce *merging loss*, rather than
only improve source accuracy. At every shared depth, report both absolute
merged accuracy and the drop from the corresponding unmerged pair. Run
the same four merging methods and identical normalization conditions. Show
absolute and pair-relative FLOPs/state sizes so extra width is not a hidden
resource advantage. Keep all seed pairs and test data reserved.

Width adds representational capacity without adding nonlinear merging
interfaces. Extra redundancy may help compression; extra specialization
could also leave it unchanged. A nine-block experiment additionally changes
the number of compositions through which errors propagate, making it a
separate depth question. Do it after the isolated width test, or report a
factorial depth/width experiment rather than attributing a joint change to
one factor.

Before committing source training, time a one-epoch run and the full-width
matching/fitting path. Group-closed Ward matching can grow expensive with
width; source training time alone is not the experiment cost. The six-block
width change fits the current map layout; a nine-block merge additionally
requires replacing hardcoded six-block/nine-map indexing with stage-derived
boundaries and three stream plus nine hidden maps. Validate its uncompressed,
oracle, residual and reload gates before independent-model merging.

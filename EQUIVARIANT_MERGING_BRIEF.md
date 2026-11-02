# Project brief: merging equivariant CNNs and equivariant Wide ResNets

## What I want to investigate

I am studying model merging for equivariant neural networks. I want to develop and evaluate a method inspired by **ZipIt**, starting with **a small equivariant CNN**, then **an equivariant Wide ResNet**. Platonic Transformers are a possible later extension, not the initial implementation target. QM9 and molecular models are also outside the initial scope.

The main question is:

> Does matching and merging features in a way that respects their geometric transformation laws retain more task performance than unconstrained feature matching or plain parameter averaging?

Treat this as a research hypothesis. Do not assume that equivariance implies better mergeability, that a proposed method will work, or that the idea is novel without checking related work.

Use author-provided architectures and training recipes wherever possible. I want to minimize mistakes in the models and data pipelines so that the new work is concentrated in merging.

## Start by inspecting this project

Read the existing repository instructions, code, environments, and experiments before changing anything. Reuse working infrastructure and preserve unrelated work. Determine whether `escnn`, `e2cnn`, ZipIt, or any training code is already present.

Then choose the smallest implementation path that supports the stages below. Record the upstream repository commit and any compatibility patches. Verify upstream file paths and command-line interfaces rather than assuming the examples below still match the latest version.

Implement progressively: establish a working small-CNN experiment before moving to the Wide ResNet. Do not turn the first implementation into a generic framework for every equivariant architecture.

## Author implementations and references

- **escnn**, the successor to e2cnn: <https://github.com/QUVA-Lab/escnn>
- Small equivariant CNN with rotated-MNIST training/evaluation tutorial: <https://github.com/QUVA-Lab/escnn/blob/master/examples/model.ipynb>
- Equivariant Wide ResNet architecture: <https://github.com/QUVA-Lab/escnn/blob/master/examples/e2wrn.py>
- Original experiment pipelines, including MNIST variants, CIFAR-10/100, and STL-10: <https://github.com/QUVA-Lab/e2cnn_experiments>
- Older planar library: <https://github.com/QUVA-Lab/e2cnn>
- General E(2)-Equivariant Steerable CNNs: <https://arxiv.org/abs/1911.08251>
- ZipIt paper: <https://arxiv.org/abs/2305.03053>
- ZipIt implementation: <https://github.com/gstoica27/ZipIt>

Important distinction: `escnn/examples/e2wrn.py` contains a model and transformation checks; executing it is not a complete CIFAR training run. The separate experiment repository contains training recipes. Its documented environment is old, so check compatibility before adopting it. Do not mix e2cnn and escnn APIs or checkpoints without an explicit conversion.

## Stage 1: a small equivariant CNN

### Architecture and task

Begin from the author's rotated-MNIST example. First reproduce its forward pass, data loading, training, and evaluation with minimal changes. Use it to establish a trustworthy starting point.

For the first controlled merging study, use **C4 rotation equivariance** and hidden features consisting of copies of the **regular representation**. C4 contains the rotations by 0, 90, 180, and 270 degrees. If changing the upstream tutorial's group or architecture, document the change and treat it as our experimental configuration, not an exact paper reproduction.

Keep the architecture small. Retain the official preprocessing and normalization unless a change is necessary and recorded. Start with one fixed group throughout the equivariant backbone and a classification readout at the end.

### Initial experiment

Train two instances of exactly the same architecture on the same training split, using different initialization/training seeds. Keep the label ordering fixed. Merge them without gradient-based retraining and evaluate on held-out data.

The first milestone is a reproducible same-task merge experiment, not a new accuracy record.

## Stage 2: an equivariant Wide ResNet

Start from the author-provided Wide ResNet and an official CIFAR-10 training recipe. Use a small supported depth/width for smoke tests before scaling to the paper's larger settings.

Prefer a fixed C4 group initially. In the inspected Wide ResNet API, the intended configuration is `N=4, f=False, r=0`: four rotations, no reflections, no intermediate subgroup restriction. Verify this against the checked-out version. This does not imply that every layer uses regular fields: inspect the actual field types, especially near the readout.

First merge models trained on the same CIFAR-10 task with different seeds. Then consider CIFAR-100 split into two disjoint class sets as a ZipIt-style cross-task setting. The class partition and separate task heads are additions to our experiment, not assumed features of the upstream scripts.

Residual connections require compatible alignments on both branches of an addition. Normalization parameters and running statistics must also be handled explicitly. Do not independently choose channel mappings for branches that must share a feature space.

## What the merging method should respect

### Feature fields are not arbitrary scalar channels

For a regular representation, one feature field contains a complete set of orientation components. With C4, each field has four components. An initial conservative alignment may permute or combine whole fields, using the same mapping for all their orientation components.

Do not independently permute or pair the four orientation entries of every field. Do not assume tensor indices are arranged in a particular field/frame order. Inspect `FieldType`, representation matrices, basis conventions, and channel slices in the selected library.

If all fields have the same representation matrix `rho(g)`, a sufficient merge map in field-major coordinates is:

```text
M = m tensor_product I_d
```

Here `m` maps copies of the representation and `d` is its dimension. In orientation-major coordinates the equivalent expression is `I_d tensor_product m`; these describe the same operation after reordering coordinates. Neither expression should be hardcoded before checking the actual feature layout and basis.

For mixed feature types, initially match only copies of the same representation. Preserve the correct action at input, intermediate, and output spaces. The general condition to verify is:

```text
M rho_source(g) = rho_merged(g) M
```

For orthogonal representations, the Moore-Penrose pseudoinverse of such a map is an intertwiner in the reverse direction. This supports ZipIt's merge/unmerge construction, but does not make compression lossless or make it commute with every nonlinearity.

### Activation matching

Use a shared calibration subset drawn only from training data. Run both source models on the same examples with identical preprocessing and deterministic evaluation settings.

Construct a similarity score between whole fields. A starting score is correlation after flattening matched examples, spatial locations, and orientation components in the same order. Include within-model and across-model similarities when implementing the ZipIt-style extension.

Do not pool away the orientation axis before measuring similarity: that can discard the structure the method is meant to preserve. Freeze a well-defined score before comparing algorithms. Alignments may be estimated globally or layerwise, but must obey residual-space constraints.

### Parameter merging

ZipIt's linear-layer rule, using column-vector features, is:

```text
W_merged = M_A W_A U_A + M_B W_B U_B
```

The `M` maps act on the layer's output features; the `U` maps reconstruct its input features. Their indices and shapes must be derived for each actual layer. Biases need output merging but no input unmerging.

This expression is not permission to treat a steerable convolution's trainable coefficients as a dense weight matrix. In escnn/e2cnn, filters are expanded from constrained kernel bases. Derive how the alignment acts on these coefficients, or explicitly transform expanded filters and solve for coefficients in the original admissible basis. Measure any projection/reconstruction residual; do not silently discard it.

Do not mutate cached expanded filters while leaving the trainable coefficients unchanged. Check train/eval cache behavior and verify that saving/reloading reproduces merged predictions.

Begin with whole-field permutations and parameter averaging. Introduce lossy ZipIt-style field combinations only after the permutation implementation passes its correctness checks. Account for concatenations, normalization, pooling, residual paths, and the classifier explicitly.

## Baselines and interpretation

At minimum compare:

1. Both source models individually.
2. Their prediction ensemble, using matching task outputs.
3. Plain parameter averaging in the original equivariant parameterization.
4. Whole-field permutation alignment followed by averaging.
5. The proposed structured ZipIt-style merge, including within-model field merging where supported.

Add an unrestricted channel-matching baseline only if it can be implemented and interpreted correctly. An arbitrary dense channel permutation may leave the original steerable kernel space; it cannot simply be written back into that parameterization. If using an unconstrained exported model or projecting back into a constrained basis, label that choice explicitly and validate it. Mark this baseline unsupported rather than producing an invalid comparison.

Corresponding-parameter averaging in a common fixed equivariant parameterization already preserves the architectural symmetry constraints. Therefore, preserving equivariance alone is not a sufficient contribution: the proposed matching must improve performance retention or the performance/compression tradeoff.

Separate exact function-preserving reparameterizations from approximate compression operations. Also separate geometrically valid linear maps from transformations that preserve an entire nonlinear architecture.

## Evaluation and essential correctness checks

Keep original training/validation/test splits, and use validation data for choosing merge hyperparameters. Do not select configurations on test performance.

Report classification accuracy, source-to-merged accuracy changes, parameter count, fraction of backbone shared, calibration-set size, and merge runtime. For cross-task merges, retain task-specific readouts and report both per-task and aggregate performance. Keep label mappings and the meaning of joint versus task-aware evaluation explicit.

Measure both hidden-feature equivariance and final prediction invariance under transformations in the configured group. A classification model's final scalar logits do not expose all failures in its hidden representations. Use representation metadata to transform features correctly.

Account for the original model's numerical/discretization error: padding, interpolation, sampling, and downsampling can affect image-grid equivariance. Measure the source models first and compare the merged model against that baseline; do not assume every valid architecture gives zero error on every sampled image transform.

Essential tests:

- A known legal whole-field permutation, propagated through all dependent layers, preserves the model's predictions within numerical tolerance.
- Identity alignment followed by averaging a checkpoint with itself reproduces that checkpoint. Do not expect a lossy greedy compression run to satisfy this automatically.
- Merge/unmerge shapes and intertwining conditions are correct for the actual representation layouts.
- Both branches of each residual addition use compatible feature coordinates.
- Merging updates the persistent parameters; a save/reload and train/eval transition preserve the intended predictions.
- Calibration and test samples do not overlap.

If BatchNorm statistics are recalibrated, use training-only data, document the procedure, and apply the same policy to the relevant baselines. Distinguish this forward-only calibration from gradient-based fine-tuning. Evaluate the initial methods without gradient-based retraining; any later fine-tuning is a separate experimental condition.

## Reproducibility and outputs

Use configuration files and one-command entry points for training, calibration, merging, and evaluation. Save source checkpoints, architecture/representation metadata, normalization state, seed, upstream commit, split identifiers, and merge settings. Seed Python, NumPy, PyTorch, and data-loader randomness explicitly as applicable.

Use two source runs for the first smoke experiment; expand to multiple seed pairs once the pipeline works. Begin with short runs and small models. Do not claim paper-level reproduction from a smoke run, or claim training/installations were verified when only source code was inspected.

Adapt filenames to the existing project, but aim to provide:

- Reproducible environment and upstream integration notes.
- Small-CNN and Wide-ResNet configurations.
- Training and checkpoint-saving entry points.
- Feature collection and representation-aware matching.
- Merging and evaluation entry points.
- Focused correctness tests.
- Machine-readable results and a concise comparison report.
- A README with exact commands and known limitations.

## First action for Codex

Inspect the project and upstream examples, identify the smallest working small-CNN configuration, and implement a short end-to-end training/checkpoint/evaluation run. Next, implement and verify legal field permutations, then plain averaging and field-aligned averaging. Extend to structured ZipIt-style compression and the Wide ResNet only after these foundations work.

Proceed with reasonable implementation choices and document them. Ask for clarification only when a missing research decision would materially change the experiment. Do not introduce Platonic Transformers, molecular preprocessing, or a large training sweep as part of the initial milestone.

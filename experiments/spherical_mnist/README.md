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

## Whole-field merging jobs

`merging.py` is the reusable adapter and runner for both families. Native S2/SO3
kernels are transformed on their input/output field axes, with the upstream
width-dependent kernel scaling accounted for. The original kernel grids and
bandwidths are retained. This first sweep uses identity internal orientation
alignment, so no SO(3) interpolation is used for matching or parameter transport.

The two phases use `jobs/30_merge_spherical_mnist.sh`, with array index 0 for
S2CNN and 1 for CNN. Submitted on 2026-10-27:

- Controls: **28628173**.
- Sweeps: **28628222**, dependent on successful completion of the whole controls
  array, with invalid dependencies cancelled automatically.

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
results/spherical_mnist/merging/sweeps/job_28628222/{s2cnn,cnn}/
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

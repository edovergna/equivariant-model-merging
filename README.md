# MNIST training validation: escnn EQ and matched CNN

This branch establishes a real-data training baseline before returning to model
merging. It uses the official escnn MNIST tutorial architecture, adapted to C4,
and a parameter-matched ordinary CNN. Both train on the same MNIST images with
uniform random quarter-turn augmentation. No interpolation or soup experiments
are implemented on this branch yet.

## Setup

Keep the existing `equi-mm` environment:

```bash
conda activate equi-mm
python scripts/setup_environment.py
```

For a fresh environment:

```bash
conda env create -f environment.yml
conda activate equi-mm
python scripts/setup_environment.py
```

Use Python 3.11 with a current patch release. The setup script preserves an
existing compatible torch/torchvision pair. For CUDA, install the appropriate
PyTorch/torchvision build for your system before running the setup script.
A C compiler is needed to build lie-learn (Xcode command-line tools on macOS).

The script installs `escnn==1.0.11` and an unmodified, pinned lie-learn source
checkout under `.deps/`. An editable source install is necessary because the
upstream distribution builds omit either compiled extensions or numerical data.
Keep `.deps/` while using this environment; rerun setup after moving the checkout.
The original escnn notebook and license are preserved in `third_party/escnn/`.
See [provenance and modifications](third_party/escnn/README.md).

`py3nj` is intentionally omitted: C4 does not require its SO(3) coefficients.
Escnn prints an optional-dependency warning, and `pip check` reports this one
missing declared dependency. The library's numerical SO(3) fallback is not used
in this experiment. Choose and pin that backend when adding spherical models.
Escnn writes mathematical caches inside its installed package directory, which
must be writable by the environment's owner.

## Validate the setup

```bash
python main.py download
python main.py inspect --device auto
python -m unittest discover -s tests -v
python main.py train --config configs/mnist/smoke.json --output-dir results/mnist/smoke --device auto
```

The smoke run uses 512 training images, 128 validation images, reduced width,
and two epochs. It checks execution and artifacts, **not classification quality
or convergence**. Its accuracy should not be used to compare the architectures.

Verified locally on 2026-10-01: eight focused tests pass; both families complete
the two-epoch smoke run on CPU and MPS. CPU checkpoint reevaluation reproduces
saved CE exactly; an MPS-trained EQ checkpoint loads on CPU with identical
accuracy and CE differing by less than 5e-8. CUDA is supported by the code path
but was unavailable for hardware testing. Full-width CPU forward passes were
checked. Full 31-epoch convergence has not yet been evaluated.

`--device auto` selects CUDA, then MPS, then CPU. All three can be explicitly
requested; unavailable devices produce an error rather than silently changing
the experiment. Training uses float32, CPU data augmentation, and portable CPU
checkpoints. No MPS CPU fallback is enabled automatically. The tests exercise
forward/backward on every device available to the current process. Results need
not be bitwise identical across backends.

## Train the validation experiment

Start with one seed and both models:

```bash
python main.py train --config configs/mnist/validation.json --seeds 0 --device auto
```

After inspecting its curves and class recalls, add the other two seeds:

```bash
python main.py train --config configs/mnist/validation.json --seeds 1 2 --device auto
```

Omitting `--seeds` runs seeds 0, 1 and 2. `--models eq` or `--models cnn` selects
one family. `--epochs` and `--width-scale` override the config; use a new
`--output-dir` for a changed protocol. Existing seed/family runs are never
silently overwritten. There is no optimizer-resume feature yet.

The default configuration uses the full tutorial field counts, batch size 64,
31 epochs, and Adam with learning rate 5e-5 and weight decay 1e-5. These are
upstream starting settings; validate convergence before fixing the later
branching/merging protocol. Training each family from scratch is the only
experiment currently performed. Keep unsuccessful seeds visible when assessing
training stability.

## Data and comparison

- Dataset: torchvision MNIST, official 60,000 training / 10,000 test partition.
- Development split: fixed stratified 55,000 training / 5,000 validation;
  actual indices are saved. Split seed is independent of model seed.
- Input: pad 28x28 images to 29x29, matching the tutorial; values remain in [0,1].
  Rotations are applied after padding. There is no fitted normalization.
- Augmentation: each training image receives one uniform C4 rotation, with
  its original digit label. Both families share data-order and augmentation
  RNG streams for a given seed.
- Evaluation: every validation image at 0, 90, 180 and 270 degrees. This is
  **C4-rotated MNIST**, not the arbitrary-angle `.amat` benchmark in the notebook.
  Rotational ambiguities such as 6/9 make per-class results worth checking.

The EQ model preserves the tutorial's six convolutions, mask, batch norms,
nonlinearities, antialiased pooling, group pooling, and classifier. Its group
order changes from C8 to C4. The ordinary CNN has unrestricted convolutions and
per-channel batch normalization, the same spatial operations and classifier
hidden width, and no group pooling. It is a local matched comparison model,
not an independently published baseline. Channel widths are chosen from
parameter counts alone.

At default width:

| Model | Trainable parameters | Hidden widths |
|---|---:|---|
| EQ | 1,036,778 | 24, 48, 48, 96, 96, 64 regular C4 fields |
| CNN | 1,038,748 | 32, 64, 64, 127, 127, 85 channels |

The parameter difference is 0.19%. One regular C4 field contains four scalar
channels, so equal parameter counts do not imply equal channel counts or FLOPs.

## Results and checkpoints

Each `results/mnist/<run>/seed_<n>/<family>/` contains:

- `config.json`: effective settings, architecture counts, package versions,
  device, git revision/dirty status, and data locations.
- `initial_validation.json` and `history.json`: pretraining and per-epoch
  metrics, including train CE, validation CE/accuracy, per-rotation results,
  per-class recall, confusion matrix, and output invariance error.
- `best.pt`: lowest validation CE over all four rotations; `last.pt`: final
  epoch. These contain model state and metadata, not optimizer-resume state.
- `best_validation.json` and `complete.json`: selected-epoch metrics and
  completion marker. Interrupted runs have no completion marker.

The experiment directory also contains `protocol.json`, `split_indices.json`,
`training.png`, and `summary.json`. Rebuild plots with:

```bash
python main.py plot --output-dir results/mnist/validation
```

Output invariance error is the mean squared Euclidean distance between class
probabilities for a rotated input and the identity input, averaged over images
and all four rotations. It is distinct from hidden-feature equivariance or a
parameter-space symmetry metric. CE is computed directly from logits.

Checkpoint loading is strict. Escnn's derived eval-mode convolution filters
are excluded by saving/loading a canonical training-mode state; batch-normalization
running statistics are retained. Checkpoints can be evaluated on another device:

```bash
python main.py evaluate --checkpoint results/mnist/validation/seed_0/eq/best.pt --device cpu
```

Training and checkpoint selection never evaluate the test split. After choosing
the protocol, explicitly request the held-out test evaluation:

```bash
python main.py evaluate --checkpoint results/mnist/validation/seed_0/eq/best.pt --split test --device auto
```

## Organization and next experiment

```text
main.py                         CLI
common/                         device, training, evaluation, artifact utilities
experiments/mnist/              dataset, model pair, validation workflow
experiments/spherical_mnist/    documented extension point; not implemented
configs/mnist/                 full validation and small smoke configurations
third_party/escnn/             upstream notebook, license, adapted model, provenance
scripts/setup_environment.py   reproducible dependency setup
tests/                         symmetry, matching, device and checkpoint checks
```

Spherical MNIST will have its own dataset, transforms, model definitions and
configs. See its [implementation boundary](experiments/spherical_mnist/README.md).
The earlier toy code and reports were removed from this branch; they remain in
git history. Ignored local legacy results were archived before cleanup at
`/tmp/equivariant-model-merging-legacy-results-20261001.tar.gz` (temporary storage;
copy elsewhere if you want to retain them long term).

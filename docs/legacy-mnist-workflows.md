# Historical workflows (through 2026-10-29)

Preserved for existing artifacts and commands. The active staged study is described
in the [root README](../README.md) and [project status](../PROJECT_STATUS.md).
Historical matcher implementations are not certified official ZipIt baselines.

# MNIST training validation: escnn EQ and matched CNN

This branch establishes a real-data training and model-merging baseline. It uses
the official escnn MNIST tutorial architecture, adapted to C4 (the original
experiment) or D4, and a parameter-matched ordinary CNN. Both train on the same
MNIST images with uniform random actions from the selected symmetry group.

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
See [provenance and modifications](../third_party/escnn/README.md).

`py3nj` is intentionally omitted: C4 and D4 do not require its SO(3) coefficients.
Escnn prints an optional-dependency warning, and `pip check` reports this one
missing declared dependency. The library's numerical SO(3) fallback is not used
in this experiment. Choose and pin that backend when adding spherical models.
Escnn writes mathematical caches inside its installed package directory, which
must be writable by the environment's owner.

## Validate the setup

```bash
python main.py download
python main.py inspect --device auto
python main.py inspect --group D4 --width-scale 0.125 --device auto
python -m unittest discover -s tests -v
python main.py train --config configs/mnist/smoke.json --output-dir results/mnist/smoke --device auto
python main.py train --config configs/mnist/d4_smoke.json --output-dir results/mnist/d4_smoke --device auto
```

The smoke run uses 512 training images, 128 validation images, reduced width,
and two epochs. It checks execution and artifacts, **not classification quality
or convergence**. Its accuracy should not be used to compare the architectures.

## D4 extension

Set `"group": "D4"` in a training configuration, or pass `--group D4` to
`train`/`inspect`. The ESCNN model keeps the original six-block tutorial layout
and replaces only its planar gspace with `flipRot2dOnR2(N=4)`. Consequently,
each regular field has eight channels: four rotations and four reflected
rotations. The matched CNN is rebuilt from the resulting D4 model's parameter
count and uses the same D4-compatible fixed mask and antialiased pooling.

Training samples all eight exact square-grid actions uniformly. Evaluation and
batch-normalization recalibration use all eight actions. The group-aware ZipIt
path uses D4 multiplication and inverse tables and permits a learned relative
D4 element for each field merge; its merge/unmerge maps commute with ESCNN's
left-regular D4 action. The basic ZipIt control still treats the eight channels
independently. Checkpoint metadata records `group: D4` and `group_order: 8`,
while configurations without a `group` field remain C4-compatible.

The original C4 CPU/MPS smoke checks were completed on 2026-10-01. On
2026-10-06, all 23 tests passed and both D4 families completed a one-epoch CPU
smoke run with strict checkpoint reload. The D4 EQ model's measured output
invariance error was below `1e-14`; the unrestricted CNN remained non-invariant.
CUDA is supported by the code path but has not yet been exercised for D4.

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
`training.png`, and `summary.json`. With multiple completed seeds, plotting also
writes `grouped_by_epoch.csv`, `grouped_summary.json`, `grouped_training.png`,
and `grouped_per_class_recall.png`. Grouped uncertainty is the sample standard
deviation across independent seeds. Rebuild plots with:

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

To inspect individual predictions, including consistency across C4 rotations:

```bash
python main.py predict \
  --checkpoint results/mnist/validation_5epoch/seed_0/eq/best.pt \
  --split test --count 20 --device auto
```

This draws a deterministic sample controlled by `--sample-seed` and prints the
true label, predictions at 0/90/180/270 degrees, and confidence at 0 degrees.
Prefer `--split validation` while developing the protocol; repeated inspection
of test examples can indirectly turn the test set into validation data.

For a visual 10x10 grid of 100 actual images and their predictions:

```bash
python main.py predict-grid \
  --checkpoint results/mnist/validation_5epoch/seed_0/eq/best.pt \
  --split test --rotation 0 --device auto
```

Each tile shows `y=` true label, `p=` prediction, and confidence. Incorrect
predictions have red labels and borders. Use `--rotation 90`, `180`, or `270`
to inspect rotated inputs, and `--output path.png` to choose the destination.

## Organization and next experiment

Train four fixed two-epoch branches per base seed and family from the completed
epoch-5 checkpoints:

```bash
python main.py branch --device auto
```

Branch training uses a fresh Adam optimizer for every clone. Shuffle and exact
C4 augmentation streams are independent across branches and deterministic per
branch epoch. The endpoint is always branch epoch 2; validation does not select
branch checkpoints. Interrupted branches resume from their saved model and
optimizer state, while completed branches are skipped. Interactive terminals
show tqdm progress and ETA for every training and validation pass.

Evaluate every pair of same-parent branches in both directions on an 11-point
linear interpolation grid:

```bash
python main.py interpolate --device auto
```

For each pair, `A->B(alpha)` is compared with the independently constructed and
evaluated `B->A(1-alpha)` model. All floating tensors in the state dictionary,
including batch-normalization buffers, are interpolated. Non-floating buffers
must agree. Results resume per interpolation point and include raw JSON, a tidy
CSV, grouped curves, and explicit state/metric symmetry errors. Pair curves are
first averaged within a base seed; grouped uncertainty is then computed across
the three independent base seeds.

For independent initializations, align branch-0 endpoints with weight-only
Hungarian matching before interpolation:

```bash
python main.py align-independent --device auto
```

CNN hidden channels are permuted consistently across adjacent layers. In the
equivariant model, only complete regular-representation fields are permuted;
coordinates within a field are never freely rearranged. The command verifies
that each aligned endpoint preserves predictions and invariance, evaluates all
three seed pairs in both directions, checks interpolation symmetry, and writes
raw-versus-aligned curves plus grouped mean and sample standard deviation under
`results/mnist/interpolations_aligned_branch0`. It requires the existing raw
independent interpolation directory for the direct comparison.

As an activation-based alternative for independent initializations, merge each
seed pair with a [ZipIt-style](https://arxiv.org/abs/2305.03053) feature
compression:

```bash
python main.py zip-independent --device auto
```

The matcher estimates post-nonlinearity correlations on a fixed training
subset, allows both within-model and cross-model feature merges, propagates
unmerge maps through the following layer, and recalibrates batch-normalization
statistics before validation. CNNs are zipped by channel. Equivariant models
are zipped only by complete C4 regular-representation fields, which keeps all
learned merge maps equivariant. Pair checkpoints, matching diagnostics, and a
grouped summary are written under `results/mnist/zipit_branch0`.

For the equivariant models, compare phase-aware field merging with a basic
channel-wise ZipIt control using:

```bash
python main.py zip-eq-variants --device auto
```

The phase-aware variant learns one of four cyclic gauges for every merged C4
regular field and constructs block-circulant merge maps that commute with the
group action. The basic control treats orientation channels independently and
therefore need not remain equivariant. Both variants start from tensor-expanded
models that exactly reproduce the ESCNN endpoints, use identical calibration
and BN-recalibration data, and report rotation invariance alongside accuracy in
`results/mnist/zipit_eq_variants_branch0`.

Snellius environment and production submissions are provided in `jobs/`.

```text
main.py                         CLI
common/                         device, training, evaluation, artifact utilities
experiments/mnist/              dataset, model pair, validation workflow
experiments/spherical_mnist/    pinned S2CNN/CNN classification, setup and training
configs/mnist/                 full validation and small smoke configurations
third_party/escnn/             upstream notebook, license, adapted model, provenance
scripts/setup_environment.py   reproducible dependency setup
tests/                         symmetry, matching, device and checkpoint checks
```

Spherical MNIST has its own dataset projection, transforms, model adapters and
configs. See its [setup and training protocol](../experiments/spherical_mnist/README.md).
The earlier toy code and reports were removed from this branch; they remain in
git history. Ignored local legacy results were archived before cleanup at
`/tmp/equivariant-model-merging-legacy-results-20261001.tar.gz` (temporary storage;
copy elsewhere if you want to retain them long term).

## QM9 Platonic Transformer pilot

Pinned upstream training patch, isolated dependencies, two-seed Slurm jobs, and
checkpoint checks are documented in [experiments/qm9/README.md](../experiments/qm9/README.md).

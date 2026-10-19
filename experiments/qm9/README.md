# QM9 Platonic Transformer endpoints

Train two independent seeds of the same scalar-regression model for a later
merging experiment. This integration adds training only; the attention merging
adapter remains separate work.

Upstream: https://github.com/niazoys/PlatonicTransformers
Pinned revision: `fd4b2c86e3d00d8f80dfbb67f8c600dbcf793f22` (MIT).
The upstream source remains in the ignored `.deps/PlatonicTransformers` directory.
Our changes are recorded in `patches/platonic-transformers/qm9-training.patch`.
`python scripts/setup_platonic_qm9.py` clones the pinned source and applies the
patch, or verifies it is already applied. It refuses unrelated tracked edits.

## Snellius

From this repository's root:

```bash
sbatch jobs/15_setup_platonic_qm9.sh
# After setup and its real-data smoke run finish successfully:
sbatch jobs/15b_time_platonic_qm9.sh
# Inspect timing_summary.json and choose the full-training wall-time limit:
sbatch jobs/16_train_platonic_qm9.sh
```

The setup job creates `.deps/platonic-qm9-env`, installs a separate CUDA 12.4
PyTorch 2.6 environment, prepares QM9 once (avoiding concurrent processing by the
seed jobs), and runs a one-epoch CPU smoke check. Override the environment path
with `PLATONIC_QM9_ENV`. The existing MNIST environment is not modified.
The intermediate timing job runs one complete epoch on an A100 using the pilot
architecture, all 110,000 training molecules, and all 10,000 validation molecules.
It keeps batch size, precision, augmentation, optimizer, and checkpointing settings;
only the epoch count and output directory change. Its scheduler therefore has a
one-epoch horizon, so this checkpoint is for timing only. It never evaluates test.

`results/qm9/timing/job_<jobid>/timing_summary.json` reports the measured epoch
(including validation/checkpointing), process startup/shutdown overhead, and the
estimated 200-epoch duration per seed, with a separate 20% margin. It also reports
the estimated GPU hours for both seeds. Two concurrently allocated GPUs should
have similar elapsed training time to one seed, while GPU hours double. Queue
time is excluded. A first epoch includes warmup and filesystem effects, so this
is an estimate. The timing job has a two-hour allocation ceiling. After reviewing
the estimate, override the training job's limit if needed, for example
`sbatch --time=12:00:00 jobs/16_train_platonic_qm9.sh`.

The training array runs seeds 0 and 1 on one A100 each. Its 24-hour limit is an
allocation ceiling, not a measured runtime estimate. No full training jobs are
submitted by the setup script.

## Manual setup and checks

Use a separate Python 3.11 environment. Install the appropriate PyTorch 2.6
build first (CPU wheels work for smoke checks), then:

```bash
python -m pip install -r experiments/qm9/requirements.txt
python scripts/setup_platonic_qm9.py
python experiments/qm9/check_training.py
python -c 'from torch_geometric.datasets import QM9; QM9(root="data/qm9")'
python .deps/PlatonicTransformers/meta_main.py qm9_regr --config configs/qm9/smoke.yaml
```

The synthetic graph check needs no data download. It verifies training,
validation, fixed split membership, training-only normalization, strict checkpoint
reload with identical predictions, overwrite protection, explicit resume, and no
automatic test evaluation. The real-data smoke config uses 64 training molecules
and 32 validation molecules from the normal split; its metrics do not establish
model quality. Run commands from this repository's root so relative paths resolve.

## Pilot protocol

`configs/qm9/pilot.yaml` uses upstream's alpha target (polarizability), k-hot atom
features, octahedral frames, learned positional frequencies, and rotation
augmentation. Both seeds share the upstream-style split (split seed 42; 110,000
training, 10,000 validation, remaining processed molecules reserved for test).
Actual indices are saved for each run. Target statistics are computed only from
that run's training molecules; there is no shared statistics cache.

This is a smaller pilot, not a reproduction of the paper's benchmark: four
layers, hidden dimension 384, 48 heads, batch size 32, 200 epochs, no EMA or early
stopping. The scatter backend and disabled `torch.compile` avoid FlashAttention
build requirements and produce simple checkpoint keys for the future merger.
No additional compiled PyG extensions are required for this QM9 path.

Each `results/qm9/alpha_pilot/seed_<seed>/` contains the effective `config.json`,
`provenance.json`, `split_indices.npz`, `statistics.json`, CSV training/validation
metrics, the best validation checkpoint, the last checkpoint (including optimizer
state), and `complete.json`. Normalization and average atom count are registered
checkpoint buffers. Checkpoint loading is strict. An existing run is never
silently overwritten; use a new output directory or explicitly resume:

```bash
python .deps/PlatonicTransformers/meta_main.py qm9_regr \
  --config configs/qm9/pilot.yaml --seed 0 \
  --system.output_dir results/qm9/alpha_pilot/seed_0 \
  --testing.resume_ckpt results/qm9/alpha_pilot/seed_0/checkpoints/last.ckpt
```

Training selects checkpoints by validation MAE. It does not run the held-out test
pass unless `testing.run_test` is explicitly enabled. The test split is reserved
while developing the later merger. Future evaluation must compare predictions
in physical target units (`prediction * scale + shift`), rather than averaging
normalized predictions with inconsistent statistics.

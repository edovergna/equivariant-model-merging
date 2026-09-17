# equivariant-model-merging

Project AI Fall/Winter 2026 on investigating Mode Connectivity/Model Merging in equivariant and non-equivariant architectures.

## Setup

```bash
conda env create --file environment.yml
conda activate equi-mm
```

## Run the first experiment

Both architectures have 128 trainable parameters. The hard-equivariant model is
trained directly, while the dense model is trained with all eight cyclic shifts
of each sample. The full experiment trains seeds 0 through 19, interpolates all
190 within-architecture checkpoint pairs at 21 values of alpha, saves raw and
summary CSV files, and creates a two-panel plot with seed-bootstrap 95% confidence
bands.

The interpolation stage compares naive linear weight interpolation,
permutation-and-sign aligned weight interpolation, convolution-specific phase
alignment, and output-space ensembling. Phase alignment additionally matches the
exact cyclic-shift symmetry of hidden convolutional feature maps. All methods
use the same checkpoint pairs and alpha values.

To retrain with intermediate snapshots and analyze how merging changes over the
course of optimization, run:

```bash
./scripts/run_intermediate_experiment.sh
```

This saves checkpoints at epochs 0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 400,
and 500 when reached. It creates a full interpolation plot for every epoch shared
by all runs, plus `merging_over_training.png`, which tracks endpoint test metrics
and merging barriers through training. This command deliberately retrains all
seeds because existing checkpoints cannot reconstruct earlier model states.

```bash
./scripts/run_first_experiment.sh
```

Outputs are written under `results/first_experiment/`. To change the training
length or output location, set `FIRST_EXPERIMENT_EPOCHS` or
`FIRST_EXPERIMENT_OUTPUT` when invoking the script.

Training runs for at most 500 epochs, uses early stopping with a default patience
of 50 epochs, and restores the best validation checkpoint. Set
`FIRST_EXPERIMENT_EPOCHS` or `FIRST_EXPERIMENT_PATIENCE` to change those limits;
set the patience to `0` to disable early stopping.

Completed checkpoints are skipped, so the script can resume an interrupted run.
Set `FIRST_EXPERIMENT_FORCE=1` to retrain every seed from scratch.

On macOS the runner uses `caffeinate` to prevent idle system sleep, so it continues
while the screen is locked. Closing the terminal or shutting down the computer
still stops the experiment.

For a single training run, use `python main.py --help`. For interpolation options,
use `python interpolate.py --help`.

## Run the capacity sweep

To test whether excess hidden-unit redundancy explains the merging barriers, run:

```bash
./scripts/run_capacity_sweep.sh
```

This trains both architectures at hidden widths 1, 2, 4, 8, 16, and 32 (16 to
512 parameters), using seeds 0 through 9. It evaluates linear, aligned, and
ensemble merging at every width, then writes `capacity_summary.csv` and
`capacity_sweep.png` under `results/capacity_sweep/`. Completed training runs
are skipped, so the command is resumable. As with the first experiment, macOS
uses `caffeinate` while the runner is active.

For a quick check or a custom run, override the whitespace-separated values:

```bash
CAPACITY_SWEEP_WIDTHS="1 8" CAPACITY_SWEEP_SEEDS="0 1" \
CAPACITY_SWEEP_EPOCHS=5 ./scripts/run_capacity_sweep.sh
```

## Run the shared-architecture projection experiment

This experiment gives the augmented and hard-equivariant models identical
ambient tensors: `Linear(8, 8C) -> tanh -> Linear(8C, 8)`. The augmented model
uses the full matrices and all cyclic shifts during training. The hard model
projects every 8-by-8 block of both gradients and parameters to the circulant
subspace, and trains on the original samples only.

```bash
./scripts/run_projection_experiment.sh
```

The default run uses hidden dimensions 8, 16, and 32 with seeds 0 through 9.
It compares hard-hard, augmented-augmented, and hard-augmented interpolation.
For the latter two it evaluates ambient merging, projection after merging, and
merging after projecting the endpoints. The final two must agree because the
projection is linear; their parameter discrepancy is saved as an implementation
check. Raw results, summaries, and a two-by-three plot are written under
`results/shared_projection/width_<hidden_dim>/`.

The hard model has the same stored ambient parameter count as the augmented
model but fewer effective degrees of freedom. For hidden dimension 8, those
counts are 128 and 16, respectively. A quick smoke run can be launched with:

```bash
PROJECTION_EXPERIMENT_HIDDEN_DIMS="8" PROJECTION_EXPERIMENT_SEEDS="0 1" \
PROJECTION_EXPERIMENT_EPOCHS=5 ./scripts/run_projection_experiment.sh
```

## Tests

```bash
python -m unittest discover -s tests
```

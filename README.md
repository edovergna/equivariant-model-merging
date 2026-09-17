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

## Tests

```bash
python -m unittest discover -s tests
```

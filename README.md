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
of each sample. The full experiment trains seeds 0 through 4, interpolates every
within-architecture checkpoint pair at 21 values of alpha, saves the raw CSV, and
creates a two-panel plot.

```bash
./scripts/run_first_experiment.sh
```

Outputs are written under `results/first_experiment/`. To change the training
length or output location, set `FIRST_EXPERIMENT_EPOCHS` or
`FIRST_EXPERIMENT_OUTPUT` when invoking the script.

For a single training run, use `python main.py --help`. For interpolation options,
use `python interpolate.py --help`.

## Tests

```bash
python -m unittest discover -s tests
```

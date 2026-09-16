# equivariant-model-merging

Project AI Fall/Winter 2026 on investigating Mode Connectivity/Model Merging in equivariant and non-equivariant architectures.

## Setup

```bash
conda env create --file environment.yml
conda activate equi-mm
```

## Run an experiment

Both architectures have 128 trainable parameters. The command writes the best
model, training history, configuration, and test metrics to the output directory.

```bash
python main.py --model equivariant --output_dir checkpoints/equivariant
python main.py --model non_equivariant --output_dir checkpoints/non_equivariant
```

Useful options include `--seed`, `--data_seed`, `--epochs`, `--batch_size`, and
`--lr`. Run `python main.py --help` for the complete interface.

## Tests

```bash
python -m unittest discover -s tests
```

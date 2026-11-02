# Jobs for the staged study

Submit from the repository root. The existing planar environment is
`${HOME}/.venvs/equi-mm`; override it with `EQUI_MM_ENV` if needed.

The new Stage 1 job is a short **CPU** two-seed smoke experiment:

```bash
sbatch jobs/stage1_mnist.sh
```

It uses `configs/mnist/stage1_smoke.json`, two CPU cores, 8 GB memory and a
15-minute limit, including checks. It does not submit a training sweep or
install dependencies. If the environment is missing, use the existing
`jobs/00_setup_environment.sh` setup job first. That older setup job installs
dependencies and downloads MNIST; it is not required on this prepared checkout.

Choose a different output directory for a rerun:

```bash
STAGE1_OUTPUT=results/stage1/my_smoke sbatch --export=ALL jobs/stage1_mnist.sh
```

The longer convergence pilot is deliberately not submitted automatically. Use
[the root README](../README.md) for its configuration and active workflow.
Earlier numbered jobs remain unchanged; see the
[historical catalog](../docs/legacy-jobs.md). Do not confuse their protocols,
checkpoint paths, or custom matchers with this new controlled study.

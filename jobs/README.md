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

## Separate-task small CNN

Completed source training array `28821419` and merge job `28821625`. See
[the results](../docs/disjoint-cnn-findings.md). Both use
`configs/mnist/stage1_disjoint_c4.json` and one A100 per task. Reproduce with:

```bash
task_train_job=$(sbatch --parsable jobs/stage1_disjoint_c4.sh)
sbatch --array=0 --job-name=equi-task-merge \
  --dependency="afterok:${task_train_job}" \
  --export=ALL,TASK_STUDY_STAGE=merge jobs/stage1_disjoint_c4.sh
```

If training has already completed and its jobs have expired from the scheduler,
submit merging without the dependency after checking both source completion
markers. Override `STAGE1_TASK_ROOT` for a new experiment; the same value must
be exported to both submissions. The job supports train and merge stages and
does not install dependencies. The official ZipIt checkout must exist at
`.deps/ZipIt` at the revision recorded in `patches/zipit/README.md`.

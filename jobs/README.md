# Snellius jobs

Submit these files from the repository root. They intentionally contain no
`--account` directive, so Slurm uses your default project account. Add your
Snellius account to both files if your login has no default association.

Before submission, copy the ignored artifact directories from the experiment
handoff into the same paths on Snellius, especially:

- `results/mnist/branches_2epoch`
- `results/mnist/interpolations_independent_branch0`

Create the Python 3.11 environment, download MNIST, and run the tests:

```bash
sbatch jobs/00_setup_environment.sbatch
```

After that job succeeds, submit the alignment experiment:

```bash
sbatch jobs/01_align_independent.sbatch
```

To submit both at once with a dependency:

```bash
setup_job=$(sbatch --parsable jobs/00_setup_environment.sbatch)
sbatch --dependency="afterok:${setup_job}" jobs/01_align_independent.sbatch
```

Both jobs use `${HOME}/.venvs/equi-mm` by default. To choose another shared
filesystem location, export `EQUI_MM_ENV` before calling `sbatch --export=ALL`.
The experiment is resumable: completed interpolation points are retained, so
resubmitting the second job continues the same output directory.

The production job uses one A100 GPU, 16 CPU cores, 100 GiB host memory, and an
eight-hour wall time. Its output is written to
`results/mnist/interpolations_aligned_branch0`; Slurm logs stay under `jobs/`.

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

To merge the independent endpoints with activation-based ZipIt instead:

```bash
sbatch jobs/02_zipit_independent.sh
```

This job does not depend on the raw or aligned interpolation outputs. It uses a
fixed training subset for activation matching, recalibrates batch-normalization
statistics, and writes resumable pair artifacts to
`results/mnist/zipit_branch0`.

To compare C4 phase-aware ZipIt against an intentionally unconstrained
orientation-channel baseline on the equivariant endpoints:

```bash
sbatch jobs/03_zipit_eq_variants.sh
```

This writes paired accuracy and invariance results to
`results/mnist/zipit_eq_variants_branch0`.

To expand the independent endpoint set to ten seeds per architecture, submit
the four-task array:

```bash
sbatch jobs/04_train_10seed_endpoints.sh
```

Tasks 0--1 train the equivariant endpoints and tasks 2--3 train the CNN
endpoints, with five seeds assigned to each task. Existing completed seed 0--2
base runs are retained. Every endpoint receives the same five base epochs and
the same two-epoch `branch_0` continuation as the original study. The resulting
twenty endpoints are written under
`results/mnist/branches_10seeds_branch0`; this deliberately omits the three
unused sibling branches.

After the endpoint array completes, run the original ZipIt baselines and the
equivariant variants concurrently:

```bash
sbatch jobs/05_zipit_10seeds_disjoint.sh
sbatch jobs/06_zipit_eq_10seeds_disjoint.sh
```

These jobs use the five non-overlapping pairs `(0,1)`, `(2,3)`, `(4,5)`,
`(6,7)`, and `(8,9)`. Consequently, every seed contributes to exactly one
independent pair-level replicate.

After fixing all choices from validation results, perform the one-time held-out
test evaluation with:

```bash
sbatch jobs/07_evaluate_locked_zipit_test.sh
```

The immutable experiment description is
`configs/mnist/zipit_c4_locked.json`. The evaluation writes a manifest with the
SHA-256 digest of every merged checkpoint and resumable test results under
`results/mnist/zipit_c4_locked_test`.

To submit both at once with a dependency:

```bash
setup_job=$(sbatch --parsable jobs/00_setup_environment.sbatch)
sbatch --dependency="afterok:${setup_job}" jobs/01_align_independent.sbatch
```

Both jobs use `${HOME}/.venvs/equi-mm` by default. To choose another shared
filesystem location, export `EQUI_MM_ENV` before calling `sbatch --export=ALL`.
The experiment is resumable: completed interpolation points are retained, so
resubmitting the second job continues the same output directory.

The production jobs use one A100 GPU, 16 CPU cores, 100 GiB host memory, and an
eight-hour wall time. Slurm logs stay under `jobs/`.

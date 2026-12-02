# Cluster launchers

The launchers expect the repository root as the working directory. They load
the pinned Python module and activate `${EQUI_MM_ENV:-$HOME/.venvs/equi-mm}`.

| Launcher | Workflow |
|---|---|
| `paper_workflow.sh` | Run any new prepare, train or merge command on Slurm |
| `00_setup_environment.sh` | Rebuild and verify the cluster environment |
| `cifar_campaign.sh`, `cifar_standing.sh` | CIFAR-10 campaign stages and standing merge |
| `pathmnist.sh`, `pathmnist_standing.sh` | PathMNIST source array and standing merge |
| `modelnet40.sh`, `modelnet40_standing.sh` | ModelNet40 source pair and standing merge |
| `standing_test.sh`, `modelnet40_test.sh` | Frozen test runs for the existing campaigns |
| `cifar_score_ablation.sh` | Paired Ward/Pearson and fitting ablation |

Use `main.py` for new training and merge runs. Run its `prepare` command
before submitting two separate `train --task` jobs into the same source
directory. The 24-field O full merge previously needed an H100 and 160 GB
of host memory. Pass those resources as Slurm overrides for a comparable run.
The older launchers remain for reproducing recorded Slurm campaigns.
Git history retains tracked launchers removed from the current workflow.

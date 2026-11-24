# Cluster launchers

Submit from the repository root using the existing planar environment
`${EQUI_MM_ENV:-$HOME/.venvs/equi-mm}`. Read a launcher's required variables and
freeze its study manifest before submission. These scripts execute selected
stages; this cleanup does not submit or authorize a new experiment campaign.

| Launcher | Role |
|---|---|
| `00_setup_environment.sh` | Install pinned cluster dependencies and validate the environment |
| `stage1_mnist.sh`, `stage1_disjoint_c4.sh` | Small CNN smoke/source controls |
| `stage2_residual_mnist.sh` | MNIST/Fashion-MNIST residual source and merge stages |
| `stage3_residual_cifar10.sh` | CIFAR residual source, merge and diagnostic stages |
| `residual_matched.sh` | Matched matcher/depth comparisons |
| `residual_width.sh`, `residual_width_extra.sh` | C4 capacity sources and comparisons |
| `width4_replication.sh` | Fresh-pair C4 ×4 comparisons and summary |
| `target_width.sh` | Fixed-source target-width comparisons |
| `unfitted_check.sh` | Same-partition unfitted/fitted validation |
| `reconstruction_fit.sh` | Existing-source reconstruction/fitting controls |
| `d4_residual.sh` | Frozen D4 gates, source training, merging and verification |
| `ordinary_resnet_*.sh` | Ordinary ResNet source, merge and summary controls |

Protocols and completed results:

- [C4 width/replication/compression](../docs/cifar10-width-study.md).
- [D4 residual confirmation and parameter matching](../docs/d4-residual-confirmation.md).
- [Matched residual and ordinary ResNet comparison](../docs/matched-residual-comparison.md).
- [CIFAR normalization/localization diagnostics](../docs/cifar10-residual.md).
- [Reconstruction fitting protocol](../docs/reconstruction-fit-validation-plan.md).
- [MNIST/Fashion residual setup](../docs/residual-mnist-setup.md).

Retired numbered jobs, migration jobs and past Slurm logs are in the local
`archive/20261124_repository_cleanup/retired/jobs/` tree. Their original versions
also remain in Git history where tracked. Active result manifests and saved code
snapshots were preserved unchanged; do not alter them to match a newer recipe.

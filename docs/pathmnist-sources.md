# PathMNIST C4 and D4 specialist sources

Train one pair per group on the official PathMNIST 28×28 release. Choose a
single disjoint 4+5 partition by minimizing the difference in official
training-set sample counts across all four-class subsets. Resolve ties
lexicographically. Keep local class indices in sorted official label order.
The training protocol records the resulting classes, train and validation
counts, checkpoint seeds, normalization and data checksum.

Both cohorts use the nine-block RGB residual backbone. Centered bilinear
resizing to a 33×33 lattice keeps the C4 and D4 stride origins consistent
with the CIFAR architecture. RGB normalization uses only the official
training images. Both cohorts receive the same uniform D4 augmentation
in input space. The regular fields are 24/48/96 for C4 and 17/34/68 for D4.
The two tasks have four and five logits respectively. This controls native
trainable size while allowing the expanded inference cost to differ.

Select by each specialist's minimum identity-view cross-entropy on the
official validation split. The source startup gate checks native/exported
logits and hidden equivariance on every group action. Keep the 7,180-image
official test split reserved. This launch trains sources for subsequent
standing-baseline evaluations.

Archive provenance is the [PathMNIST release](https://zenodo.org/records/10519652)
and the [MedMNIST v2 protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/).

```bash
python -m experiments.pathmnist prepare --out results/pathmnist_c4_d4_pair0_20261130
```

The training array uses `jobs/pathmnist.sh` with `PATHMNIST_CONFIG` and
`PATHMNIST_OUT`. Tasks 0–3 correspond to C4/A, C4/B, D4/A and D4/B.

The frozen split for pair 0 is A = [1, 3, 5, 8] and B = [0, 2, 4, 6, 7].
Task A has 44,977 training patches and 4,999 validation patches. Task B
has 45,019 and 5,005. The C4 models have 2,166,205 and 2,166,302 trainable
parameters. The D4 models have 2,172,554 and 2,172,623. Seeds 0 and 10000 are reused
across groups. Array 29895261 records the four 50-epoch launches.

## Standing validation comparison

Use the frozen trained sources and run the [standing baseline
suite](../EquiZipIt_Standing_Evaluation_Baselines.md) under both groups.
Compare three shared blocks with all nine shared, at one source's width.
Weight averaging and equivariant alignment plus averaging apply only at
nine blocks. Both are recorded as `not_applicable` at three blocks.
The four-class and five-class heads keep their respective label mappings.
The primary metric is the mean of the two known-task accuracies on the
10,004 official validation patches. Symmetry and rotation diagnostics
cover all group elements on a common recorded validation subset.

Matching uses 1,024 task-balanced training patches. BN recalibration uses
4,096 task-balanced training patches with identity views for both groups.
The two depths reuse the same maps per group. Projection starts from the
exact saved scalar checkpoint and records its hash. The external test set
remains reserved.

```bash
python -m experiments.pathmnist_standing --group C4 \
  --source results/pathmnist_c4_d4_pair0_20261130 \
  --output results/pathmnist_standing_pair0_current
```

Use D4 for the second group. The launch manifest is under
`results/pathmnist_standing_pair0_20261130`.

The initial baseline array 29905962 stopped at strict source loading
because its model instances contained derived ESCNN filter buffers.
Array 29927212 retries with canonical training-state loading before
export. It uses the original source checkpoints and writes to
`results/pathmnist_standing_pair0_retry_20261201`.

Both retry tasks completed and all structured methods passed the FP32
symmetry gates. Fitted EquiZipIt achieved 98.00% at three shared blocks
for both groups. At full sharing it reached 97.35% for C4 and 97.13%
for D4. The corresponding uncompressed scores were 99.64% and 99.56%.
The full merges used 3.90 and 7.82 GFLOPs, respectively, versus 7.80 and
15.64 GFLOPs for the ensembles. Fitted EquiZipIt led the equivariant
methods in all four cases. Fitted scalar ZipIt scored higher in both
D4 cases. These results cover one specialist pair per group on validation.
The [run summary](../results/pathmnist_standing_pair0_retry_20261201/summary.json)
records every baseline, including the archived partial averaging measurements
from before the applicability update.

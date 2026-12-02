# CIFAR-10 C4 standing-baseline comparison

The [standing protocol](../EquiZipIt_Standing_Evaluation_Baselines.md)
governs new full comparisons. The November CIFAR campaign and CATH pilots
predate this protocol. Their frozen outputs remain available.

The C4 adapter uses frozen campaign pair 0 (seeds 0 and 10000), the
5,000-example development validation split, and one source's channel width
at every interface. It evaluates three-block partial sharing and nine-block
full sharing. The target action uses the existing canonical left regular
C4 field ordering. The uncompressed reference runs both specialist models.

The primary metric is identity-view mean task-aware accuracy, equally
weighting the two five-class tasks. The joint column retains the campaign's
within-head softmax heuristic as an auxiliary metric. All methods use the
same validation inputs and the same training-input budget for calibration
and BN recalibration. The archived rows retain their original calibration.
The 16-image hidden probe uses fixed recorded training IDs and all four
actions. Validation predictions also cover all four actions.

The alignment baseline uses the cached Pearson sufficient statistics to
score all right alignments. It takes the mean across the four orientations
and assigns entire fields one-to-one. Each stage retains one stream map.
The projection baselines load byte-identical copies of the existing scalar
checkpoints, preserve their channel order, and record their predecessor hash.
The full spatial and channel projection applies to kernels, shortcuts, suffix
decoders and invariant heads as applicable. The projected models tie BN affine
values across each field and recalculate running moments on training inputs.

Each comparison saves its required-row statuses, checkpoint and prediction
hashes, source hashes, map diagnostics where applicable, group probe results,
batch-one latency and memory, dense parameter and state counts, and measured
convolution and matrix FLOPs. Setup timing covers checkpoint materialization
and, for new methods, alignment or projection and BN recalibration.

From the repository root with the cluster environment active:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_evaluation_baselines.py
run=results/cifar_c4_standing_current
python -m experiments.cifar_standing --depth 3 --output "$run/blocks_3"
python -m experiments.cifar_standing --depth 9 --output "$run/blocks_9"
```

The Slurm launcher is `jobs/cifar_standing.sh`. Set `STANDING_OUT` to a
fresh run directory and redirect stdout to the run. For a run with a saved
launch manifest, use `python -m scripts.summarize_cifar_standing "$run"` to
verify and summarize the completed sweep. This adapter covers the
frozen C4 CIFAR campaign. CATH and other dataset evaluators still require
their corresponding adapters before they can serve as standing-protocol runs.

## Pair 0 validation results

Slurm array `29888919` completed both depths. The table applies the
current rule that the averaging baselines are only applicable at full
sharing. The archived results retain the earlier partial measurements.
The two source accuracies on their own tasks were 95.16% and 96.24%.

| Method | Three shared blocks | Nine shared blocks |
|---|---:|---:|
| Uncompressed source ensemble | 95.70% | 95.70% |
| ZipIt! | 93.64% | 85.78% |
| Weight averaging | N/A | 34.02% |
| Equivariant alignment + averaging | N/A | 83.10% |
| ZipIt! + projection | 89.62% | 35.12% |
| EquiZipIt | 93.68% | 86.98% |
| EquiZipIt + fit | 94.36% | 90.68% |
| ZipIt! + fit | 94.14% | 90.84% |
| ZipIt! + fit + projection | 91.00% | 55.08% |

Entries report mean task-aware identity-view accuracy. All merged methods
used 14.33 GFLOPs at three blocks and 8.29 GFLOPs at nine blocks, versus
16.57 GFLOPs for the ensemble. Structured rows were below 1.9e-6 maximum
hidden relative RMS at both depths. The projected checkpoints satisfied the
symmetry gate despite their accuracy loss. This is a single validation pair.
The [run summary](../results/cifar_c4_standing_pair0_20261130/summary.json)
retains both task-aware and auxiliary joint scores.

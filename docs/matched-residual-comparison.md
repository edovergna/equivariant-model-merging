# Ordinary ResNet CIFAR-10 fitting reference

## Completed ordinary ResNet fitting portability pilot

All gate, two-pair comparison and summary jobs completed with exit zero.
36 condition rows; saved prediction accuracies independently reproduced.
Default raw identity-view fit, relative ridge 1e-4:

| Shared blocks | ZipIt Avg | Fitted Avg | Gain | Joint before → after |
|---|---:|---:|---:|---:|
| 3 | 95.93 ± 0.01 | 96.60 ± 0.20 | +0.67 pp | 80.66 → 81.84 |
| 6 | 95.02 ± 0.37 | 95.89 ± 0.69 | +0.87 pp | 78.12 → 80.55 |
| 9 | 92.45 ± 1.03 | 94.55 ± 0.47 | +2.10 pp | 73.76 → 79.04 |

Default gains on pairs 0/1: 0.80/0.54, 1.10/0.64 and 3.16/1.04 pp.
Held-out reconstruction improves at all 12 interfaces in both pairs. Ridge
curves are stable over 1e-6..1e-2. Results support portability to an ordinary
architecture; they do not establish novelty or an equivariance result.
All automatic initial-partition mean/copy duplicate diagnostics failed
(max logit errors about 0.22–0.43); required uncompressed/oracle recovery,
feature-site parity, official transport audit and strict reload passed.
Retain flags; do not invent a cause for the duplicate failures.
Five source pairs are trained, but merge results currently cover only 0/1.

The pinned architecture, source training, and scalar merge adapters are in
`experiments/planar/ordinary_resnet.py`, `ordinary_training.py`, and
`ordinary_merging.py`. Configuration: `configs/cifar10/ordinary_resnet20_x4.json`.
The `jobs/ordinary_resnet_{check,train,merge,summary}.sh` launchers and
`scripts/summarize_ordinary_merges.py` reproduce this control. Artifacts:
`results/ordinary_resnet_launch_20261111T082842Z/merge_summary/`.
All scores are development-validation results; the test set remains reserved.

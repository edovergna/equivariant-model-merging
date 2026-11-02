# Stage 1 CPU smoke verification — 2026-11-02

This verifies execution and structural correctness. Two epochs on 512 images
produce near-chance classifiers, so these accuracies do **not** assess whether
merging preserves learned task performance. The next experiment is the
source-convergence pilot, followed by structured matching.

Configuration: [`stage1_smoke.json`](../configs/mnist/stage1_smoke.json).
Two independent training seeds (0, 1), 128 validation images at four exact C4
rotations, 128 training images for activation matching, and 256 for BN resets.
The model contains 3, 6, 6, 12, 12, 8 regular C4 fields and a 64-unit invariant
classifier hidden layer: 17,606 trainable parameters. One field is four scalar
orientation components. Both averaging candidates are single native models;
the probability ensemble retains 35,212 parameters.

| Baseline | Original/averaged BN accuracy | Training-reset BN accuracy |
|---|---:|---:|
| source_a | 12.50% | 17.97% |
| source_b | 14.06% | 14.06% |
| prediction_ensemble | 15.62% | 15.62% |
| parameter_average | 9.38% | 8.59% |
| field_aligned_average | 8.59% | 9.38% |

Correctness evidence:

- Known legal field permutation: maximum prediction difference
  `2.023e-06`; selected permutation:
  `2.503e-06`. Per-element check tolerances:
  absolute 3e-5, relative 3e-4.
- Expanded-filter transport residual and permutation/intertwiner residual:
  `0.0e+00`
  and `0.0e+00`.
- Explicit M/U shape, pseudoinverse and intertwining checks passed at all seven
  hidden interfaces. M=1/2[I,P], U=[I;P^T], MU=I.
- Self-averaging reproduces the exact persistent state. All eight single-model
  artifacts passed strict reload and train/eval cache-transition checks.
- An independent `main.py evaluate` invocation on the final aligned/reset
  checkpoint reproduced the saved validation accuracy and cross-entropy.
- Maximum hidden equivariance relative RMS over six blocks and all evaluated
  single-model conditions: `1.342e-06` on the eight-image training probe.
  Maximum final-logit rotation difference: `4.649e-06`.
- Regression suite: 29 passed; one CUDA-only test skipped. Final focused native
  study suite: three passed. CPU checks do not establish CUDA correctness.

Matching uses one-to-one Hungarian assignment on post-activation field Pearson
correlations, without right-regular shifts. It is neither a lossy within-source
matcher nor an official ZipIt baseline. BN reset is training-only, forward-only;
merging performs no gradient updates. No test images are evaluated.

Raw local artifacts: `results/stage1/final_20261102/merging/`. The final merge
reuses the source training from the completed end-to-end run at
`results/stage1/verified_20261102/training/`; source hashes are recorded. Earlier
`smoke_20261102` is an intermediate development run, not the canonical result.
The full results, source/implementation hashes, representation matrices,
calibration indices and per-layer errors are in its JSON/CSV files. Reproduce
with the command in the root README and a fresh output directory.

# Reconstruction fitting evaluation

The [paper evaluation plan](paper-evaluation-plan.md) defines the CIFAR-10,
PathMNIST and ModelNet40 cohorts and the comparison of held-out reconstruction
against task-aware and joint accuracy. The [fitting derivation](reconstruction-fit-derivation.md)
specifies the anchored solver and the local guarantee.

Each paired comparison reuses the same partition, capacity, calibration rows
and BN-recalibration inputs. Measure per-interface reconstruction on fitting
activations and on an independent subset of training inputs. Report both
accuracy metrics and retain each pre-specified source pair.

The reusable planar diagnostics are in
[fit_ablation.py](../experiments/planar/fit_ablation.py).

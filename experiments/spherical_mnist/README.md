# Reserved: spherical MNIST

This experiment is intentionally not implemented or exposed in the CLI yet.
First validate the planar MNIST models and training protocol.

When added, keep its dataset projection, SO(3) rotations, model definitions,
and configuration in this package and `configs/spherical_mnist/`. The planned
reference is [Equivariance versus Augmentation for Spherical Images](https://arxiv.org/abs/2202.03990)
and its [implementation](https://github.com/JanEGerken/sem_seg_s2cnn).

Reuse `common/runtime.py` for devices and artifacts, and `common/engine.py`
for classification only where its assumptions apply. Supply spherical input
transformations through the evaluator's action interface. A segmentation task
will need its own evaluator and transformed labels.

Do not reuse the planar C4 symmetry-error tolerance or interpret sampled SO(3)
rotations as exact grid permutations. Pin and validate the spherical dependency
stack independently; revisit py3nj versus the numerical coefficient backend
before creating any SO(3) checkpoints. This placeholder adds no spherical
dependencies to the current experiment.

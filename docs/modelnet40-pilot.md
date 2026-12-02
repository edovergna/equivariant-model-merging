# ModelNet40 cube-rotation pilot

The experiment uses the [official ModelNet40 CAD meshes](https://modelnet.cs.princeton.edu/download.html)
from [Wu et al., 3D ShapeNets](https://arxiv.org/abs/1406.5670).
The release at `https://modelnet.cs.princeton.edu/ModelNet40.zip` has SHA-256
`42dc3e656932e387f554e25a4eb2cc0e1a1bd3ab54606e2a9eae444c60e536ac`.
The archive stays under `data/modelnet40/`. The 2,468 official test models
are reserved. The loader only indexes their filenames when checking the split.

A seeded per-class 15% holdout from the 9,843 official training meshes
provides validation. The 20+20 class partition minimizes training-count
imbalance among 2,048 seeded candidate partitions. Source 0 uses 4,182 training
and 738 validation meshes. Source 1 uses 4,183 training and 740 validation
meshes. The run protocol records exact mesh IDs and class mappings.

Each OFF mesh is centered at its bounding-box midpoint and scaled isotropically
to fit a cube with one voxel of margin. The voxelizer samples 8,192
deterministic, area-weighted points from the surface, then splats them into a
32³ grid with trilinear weights and normalizes its peak density. Sampling
and voxelization are verified under all 24 proper cube rotations.

The pilot reuses the CATH cube-regular ResNet with 3, 6, and 12 regular
fields across three two-block stages. The classifiers each have a separate
20-class head. Before training, each model must pass hidden-equivariance and
export checks on all 24 rotations. The 30-epoch runs select their checkpoints
by own-task validation loss. The training code saves optimizer state, learning
curves, checkpoints and hashes. The run records the code snapshot and cached
voxel hashes.

```bash
run=results/modelnet40_cube_pilot_20261201
python -m experiments.modelnet40.run prepare --out "$run"
python -m experiments.modelnet40.run train --out "$run" --source 0 --device cuda
python -m experiments.modelnet40.run train --out "$run" --source 1 --device cuda
```

The source array uses `jobs/modelnet40.sh` with `MODELNET40_OUT`.
The next evaluation stage is the standing merge comparison on validation
with the two heads kept separate.

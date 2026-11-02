# Official ZipIt reference

Repository: https://github.com/gstoica27/ZipIt
Pinned revision: `1b6ca40ba7fa6203b3bb5511d404f756d3274372`
License: MIT; upstream notice retained in `LICENSE`.

The checkout is `.deps/ZipIt`. Recreate/verify it with:

```bash
python experiments/spherical_mnist/zipit_protocol.py setup
```

No upstream source patches are applied. The runner loads the exact AST function
bodies for matching and reference checks, avoiding imports of unrelated optional
FFCV/CLIP/clustering dependencies. It verifies the commit and clean checkout, and
records source hashes in every run. The locally necessary S2/SO3 and BN1d adapters
are tested against the upstream Conv2d, Linear, BatchNorm, and reset functions.

The upstream reset helper only recognizes BatchNorm2d. Our adaptation recognizes
tracked BatchNorm1d/2d/3d and uses FP32 because S2CNN's custom FFT kernels require
it. This is an explicit adaptation, not an unmodified use of the full graph runner.
The official implementation's running-variance propagation uses M, whereas the
paper writes M squared. We follow the code and reset all running statistics before
the primary recalibrated evaluation. The learned BN affine parameters stay fixed.

The upstream matcher infers the number of sources from its reduction argument.
The audited two-source baseline therefore fixes r=0.5 and varies prefix depth;
arbitrary intermediate widths must not be passed to it as though r only changed
output size. Upstream normalization epsilons, tie behavior, and budget bookkeeping
are retained rather than silently replaced by our previous custom matcher.

# Pinned spherical convolution sources

- `sem_seg_s2cnn`: https://github.com/JanEGerken/sem_seg_s2cnn,
  revision `9a7093e28704cc3c317fa68d4f41ae3ef461c93d`.
- `lie_learn`: https://github.com/AMLab-Amsterdam/lie_learn,
  revision `edf012f5f60af320175d2e6269db78b984b5bfc3`.

Both use MIT licenses, preserved here. Sources are fetched and verified by
`scripts/setup_spherical_mnist.py`; modifications are applied only in isolated
`.deps/sem_seg_s2cnn` and `.deps/spherical-lie-learn` checkouts.

`modern-runtime.patch` replaces removed NumPy aliases and the remaining legacy
complex FFT call, uses contiguous complex views, replaces pynvrtc compilation
with CuPy RawModule while retaining the original CUDA kernel strings, and makes
Fourier-data caching content-addressed, atomic, and process-safe. All launch
arguments remain device addresses on the supplied PyTorch CUDA stream.

`lie-learn-compat.patch` updates removed NumPy aliases and collections.Iterable.
It does not change coefficient tables or representation conventions. This source
copy is separate from the LieLearn checkout used by the planar experiments.

The adapter imports the public classifier and projection definitions directly;
it does not silently replace spherical group convolution by a planar or finite-
group approximation. The ordinary classifier retains the upstream topology with
parameter-matched widths. The full training protocol, augmentation changes,
compatibility checks, and remaining numerical assumptions are documented under
`experiments/spherical_mnist/README.md`.

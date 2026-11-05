# Upstream MNIST model

The preactivation residual-block adaptation is recorded separately in
[`residual_provenance.json`](residual_provenance.json) and
[`residual_block.py`](residual_block.py). Its grayscale residual experiment
and departures from the full upstream WRN are documented in
[the prepared residual setup](../../docs/residual-mnist-setup.md).

Source: [QUVA-Lab/escnn `examples/model.ipynb`](https://github.com/QUVA-Lab/escnn/blob/9ad44cc37d694d9c805c4fef4d16722a254b3bf2/examples/model.ipynb)
at commit `9ad44cc37d694d9c805c4fef4d16722a254b3bf2`.

`model.ipynb` is the **unmodified** upstream notebook, including its original
outputs. Those outputs are not results of this repository. `LICENSE` is the
upstream BSD 3-Clause Clear license. `provenance.json` records the revision and
notebook SHA-256. The runtime dependency is pinned separately to `escnn==1.0.11`.

`tutorial_model.py` extracts the model from cell 4, with these changes:

- Class renamed from `C8SteerableCNN` to `SteerableCNN`.
- The planar group is a constructor argument: C4 remains the default, and D4
  uses `flipRot2dOnR2(N=4)` for four rotations plus four reflections. The
  upstream C8 model is therefore still reduced to four rotational steps.
- Six field counts are constructor arguments; defaults remain
  `(24, 48, 48, 96, 96, 64)`. The smoke configuration scales these down.
- Each `R2Conv` uses the public `recompute=True` option. Otherwise escnn shares
  cached basis modules between separately constructed models: moving a model
  to MPS can leave a later CPU model referring to MPS buffers. Independent
  basis buffers are required for device isolation.
- Imports, docstring, affected comments, and whitespace were adjusted.

The six convolution blocks, kernel sizes, padding, mask, batch normalization,
ReLU, Gaussian antialiased pooling, group pooling, and 64-unit classification
head retain the tutorial's structure. No escnn library code is modified.

Experiment-level differences from the notebook (outside this model file):

- torchvision's standard MNIST source images replace downloaded `.amat` files.
- C4 augmentation uses exact `torch.rot90`; the D4 extension adds exact
  horizontal reflection followed by a quarter turn. Both act after the same
  29x29 padding rather than using the tutorial's resize/continuous-angle
  rotation pipeline.
- A fixed stratified validation holdout replaces repeated test evaluation.
- Training batches are shuffled with explicit RNG streams; both families use
  the same data order and rotations for a given seed.
- Checkpoints and metrics are saved; device selection includes CPU/CUDA/MPS.
- Adam, learning rate `5e-5`, weight decay `1e-5`, batch size 64, and 31 epochs
  follow the notebook. These are starting settings, not tuned results.

The ordinary CNN is a local comparison model, **not an upstream published
baseline**. It uses PyTorch convolutions/BN and escnn's fixed mask/blur pooling;
its widths are selected to match the EQ trainable parameter count within 2%.

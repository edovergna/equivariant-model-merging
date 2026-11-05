"""C4 adaptation of escnn/examples/e2wrn.py::WideBasic.

Upstream 9ad44cc37d694d9c805c4fef4d16722a254b3bf2, BSD 3-Clause Clear
(see LICENSE). Changes and source hash are recorded in residual_provenance.json.
"""

from escnn import nn as enn


def convolution(in_type, out_type, kernel_size, stride=1):
    return enn.R2Conv(
        in_type,
        out_type,
        kernel_size,
        stride=stride,
        padding=kernel_size // 2,
        bias=False,
        sigma=None,
        frequencies_cutoff=lambda r: 3 * r,
        recompute=True,
    )


class WideBasic(enn.EquivariantModule):
    """Author preactivation block, including the preactivated projection shortcut."""

    def __init__(self, in_type, inner_type, out_type=None, stride=1):
        super().__init__()
        self.in_type = in_type
        self.out_type = in_type if out_type is None else out_type
        if in_type.gspace.rotations_order != 4:
            raise ValueError("This adaptation is explicitly for C4")
        self.bn1 = enn.InnerBatchNorm(in_type, momentum=0.1)
        self.relu1 = enn.ReLU(in_type, inplace=False)
        self.conv1 = convolution(in_type, inner_type, 3)
        self.bn2 = enn.InnerBatchNorm(inner_type, momentum=0.1)
        self.relu2 = enn.ReLU(inner_type, inplace=False)
        self.conv2 = convolution(inner_type, self.out_type, 3, stride)
        self.shortcut = (
            convolution(in_type, self.out_type, 1, stride)
            if stride != 1 or in_type != self.out_type
            else None
        )

    def forward(self, x):
        normalized = self.relu1(self.bn1(x))
        branch = self.conv2(self.relu2(self.bn2(self.conv1(normalized))))
        skip = x if self.shortcut is None else self.shortcut(normalized)
        return branch + skip

    def evaluate_output_shape(self, input_shape):
        return (
            self.shortcut.evaluate_output_shape(input_shape)
            if self.shortcut is not None
            else input_shape
        )

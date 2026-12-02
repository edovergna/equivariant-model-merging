"""Tutorial-derived EQ model and a parameter-matched ordinary CNN."""
import torch
from torch import nn
from escnn import gspaces, nn as enn

from third_party.escnn.tutorial_model import SteerableCNN

TUTORIAL_FIELDS = (24, 48, 48, 96, 96, 64)
KERNELS = (7, 5, 5, 5, 5, 5)
PADDINGS = (1, 2, 2, 2, 2, 1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TensorOperator(nn.Module):
    """Reuse upstream fixed mask/blur operators with ordinary tensor features."""
    def __init__(self, operator):
        super().__init__()
        self.operator = operator

    def forward(self, x):
        return self.operator(enn.GeometricTensor(x, self.operator.in_type)).tensor


def planar_space(group):
    group = group.upper()
    if group == "C4":
        return gspaces.rot2dOnR2(N=4)
    if group == "D4":
        return gspaces.flipRot2dOnR2(N=4)
    raise ValueError(f"Unsupported planar symmetry group: {group}")


class OrdinaryCNN(nn.Module):
    """Same six spatial blocks and head; unrestricted kernels and per-channel BN.

    No group pooling: each ordinary channel is a freely learned feature.
    Fixed masking and antialiased pooling are reused directly from escnn.
    """
    def __init__(self, channels, group="C4"):
        super().__init__()
        space = planar_space(group)

        def scalar_type(size):
            return enn.FieldType(space, size * [space.trivial_repr])

        self.mask = TensorOperator(enn.MaskModule(scalar_type(1), 29, margin=1))
        blocks = []
        previous = 1
        for width, kernel, padding in zip(channels, KERNELS, PADDINGS):
            blocks.append(nn.Sequential(
                nn.Conv2d(previous, width, kernel, padding=padding, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            ))
            previous = width
        self.blocks = nn.ModuleList(blocks)
        self.pool1 = TensorOperator(enn.PointwiseAvgPoolAntialiased(
            scalar_type(channels[1]), sigma=0.66, stride=2))
        self.pool2 = TensorOperator(enn.PointwiseAvgPoolAntialiased(
            scalar_type(channels[3]), sigma=0.66, stride=2))
        self.pool3 = TensorOperator(enn.PointwiseAvgPoolAntialiased(
            scalar_type(channels[5]), sigma=0.66, stride=1, padding=0))
        self.fully_net = nn.Sequential(
            nn.Linear(channels[-1], 64), nn.BatchNorm1d(64),
            nn.ELU(inplace=True), nn.Linear(64, 10),
        )

    def forward(self, x):
        x = self.mask(x)
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == 1:
                x = self.pool1(x)
            elif index == 3:
                x = self.pool2(x)
        return self.fully_net(self.pool3(x).flatten(1))


def ordinary_parameter_count(channels):
    previous, total = 1, 0
    for width, kernel in zip(channels, KERNELS):
        total += previous * width * kernel**2 + 2 * width
        previous = width
    return total + channels[-1] * 64 + 64 + 2 * 64 + 64 * 10 + 10


def matched_channels(fields, target):
    # Search widths only, never validation performance. Preserve channel ratios.
    candidates = {tuple(max(1, round(v * i / 1000)) for v in fields)
                  for i in range(1, 8001)}
    return min(candidates, key=lambda c: (abs(ordinary_parameter_count(c) - target), c))


def build_model(family, width_scale=1.0, group="C4"):
    if family not in ("eq", "cnn"):
        raise ValueError(f"Unknown model family: {family}")
    if not 0 < width_scale <= 4:
        raise ValueError("width_scale must be in (0, 4]")
    group = group.upper()
    if group not in ("C4", "D4"):
        raise ValueError(f"Unsupported planar symmetry group: {group}")
    fields = tuple(max(1, round(v * width_scale)) for v in TUTORIAL_FIELDS)
    reference = SteerableCNN(group=group, group_order=4, fields=fields)
    target = count_parameters(reference)
    channels = matched_channels(fields, target)
    ordinary_count = ordinary_parameter_count(channels)
    mismatch = abs(ordinary_count - target) / target
    if mismatch > 0.02:
        raise ValueError(f"Could not match parameter count within 2%: {mismatch:.2%}")
    model = reference if family == "eq" else OrdinaryCNN(channels, group)
    # R2Conv initially registers a derived `filter` even though training=True.
    # Calling train() removes it and establishes the canonical checkpoint schema.
    model.train()
    return model, dict(
        family=family, group=group, group_order=4 if group == "C4" else 8,
        fields=list(fields), cnn_channels=list(channels),
        eq_parameters=target, cnn_parameters=ordinary_count,
        parameter_mismatch_fraction=mismatch, trainable_parameters=count_parameters(model),
        matching="trainable parameters; shared depth, kernels, padding and fixed pooling",
    )

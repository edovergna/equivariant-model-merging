"""C4/D4 residual-CNN sources for grayscale datasets and CIFAR-10; never submits jobs."""

import json
from pathlib import Path

from torch import nn
from escnn import nn as enn

from training.planar.models import count_parameters, planar_space
from third_party.escnn.residual_block import WideBasic, convolution

ROOT = Path(__file__).resolve().parents[2]


class ResidualCNN(nn.Module):
    """Six author-style preactivation blocks; regular fields throughout."""

    def __init__(self, fields=(6, 12, 24), blocks_per_stage=(2, 2, 2), num_classes=5,
                 input_channels=1, input_size=29, group="C4"):
        super().__init__()
        self.group = group
        self.gspace = planar_space(group)
        self.group_order = self.gspace.fibergroup.order()
        self.in_type = enn.FieldType(self.gspace, [self.gspace.trivial_repr] * input_channels)
        types = [enn.FieldType(self.gspace, [self.gspace.regular_repr] * f) for f in fields]
        self.fields, self.blocks_per_stage = tuple(fields), tuple(blocks_per_stage)
        self.input_size = input_size
        self.mask = enn.MaskModule(self.in_type, input_size, margin=1)
        self.stem = convolution(self.in_type, types[0], 5)
        blocks, previous, self.stage_ends = [], types[0], []
        self.block_stages = []
        for stage, (out_type, count) in enumerate(zip(types, blocks_per_stage)):
            for index in range(count):
                stride = 2 if stage > 0 and index == 0 else 1
                blocks.append(WideBasic(previous, out_type, out_type, stride))
                self.block_stages.append(stage)
                previous = out_type
            self.stage_ends.append(len(blocks) - 1)
        self.blocks = nn.ModuleList(blocks)
        self.final_bn = enn.InnerBatchNorm(previous, momentum=0.1)
        self.final_relu = enn.ReLU(previous, inplace=False)
        self.head = nn.Linear(fields[-1], num_classes)
        nn.init.zeros_(self.head.bias)

    def forward_features(self, images):
        value = self.stem(self.mask(enn.GeometricTensor(images, self.in_type)))
        for block in self.blocks:
            value = block(value)
        return self.final_relu(self.final_bn(value))

    def forward(self, images):
        value = self.forward_features(images).tensor
        # Average over group coordinates and spatial sites; retain field identity.
        pooled = value.reshape(len(value), self.fields[-1], self.group_order, *value.shape[2:]).mean((2, 3, 4))
        return self.head(pooled)

    def interface_plan(self):
        """Stage-tied stream maps plus independent main-branch hidden maps."""
        interfaces = [dict(name="stem", path="stem", fields=self.fields[0], stream_map="stage1")]
        for i, (block, stage) in enumerate(zip(self.blocks, self.block_stages)):
            interfaces.extend(
                [
                    dict(
                        name=f"block{i+1}/hidden",
                        path=f"blocks.{i}.relu2",
                        fields=len(block.conv1.out_type.representations),
                        stream_map=None,
                    ),
                    dict(
                        name=f"block{i+1}/output",
                        path=f"blocks.{i}",
                        fields=self.fields[stage],
                        stream_map=f"stage{stage+1}",
                    ),
                ]
            )
        return interfaces


def build_residual_model(architecture, width_scale=1.0, group="C4", family="eq", task="a"):
    if family != "eq" or group not in ("C4", "D4"):
        raise ValueError("Residual sources require the C4 or D4 equivariant family")
    fields = tuple(max(1, round(f * width_scale)) for f in architecture["fields"])
    channels, size = architecture.get("input_channels", 1), architecture.get("input_size", 29)
    if architecture.get("readout") is not None:
        raise ValueError("The paper specialists use linear task heads")
    model = ResidualCNN(fields, architecture["blocks_per_stage"], num_classes=5,
                        input_channels=channels, input_size=size, group=group)
    model.train()
    provenance = json.loads((ROOT / "third_party/escnn/residual_provenance.json").read_text())
    metadata = dict(
        name=f"{group} regular-field preactivation residual CNN",
        fields=list(fields),
        scalar_widths=[model.group_order * f for f in fields],
        blocks_per_stage=architecture["blocks_per_stage"],
        identity_shortcuts=sum(b.shortcut is None for b in model.blocks),
        projection_shortcuts=sum(b.shortcut is not None for b in model.blocks),
        input_channels=channels,
        input_size=size,
        group=group,
        output_classes=5,
        readout="mean over group and space, linear task head",
        trainable_parameters=count_parameters(model),
        upstream=provenance,
        interface_plan=model.interface_plan(),
    )
    return model, metadata

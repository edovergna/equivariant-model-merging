"""A residual regular-field network on cubic voxel grids."""
import math
import torch
from torch import nn

from training.volumetric.cube import ORDER, rotate, rotation_group


class CubeConv(nn.Module):
    """Expand one spatial kernel per output field, with its rotated translates."""

    def __init__(self, inputs, fields, kernel=3, *, lift=False, bias=False, group_name='O'):
        super().__init__()
        group, rotations = rotation_group(group_name)
        self.order = group.order
        orientations = 1 if lift else self.order
        self.inputs, self.fields, self.kernel, self.lift = inputs, fields, kernel, lift
        self.weight = nn.Parameter(torch.empty(fields, inputs, orientations * kernel**3))
        self.bias = nn.Parameter(torch.zeros(fields)) if bias else None
        nn.init.kaiming_uniform_(self.weight.flatten(1), a=math.sqrt(5))
        lattice = torch.arange(orientations * kernel**3).reshape(orientations, kernel, kernel, kernel)
        pulls = [rotate(lattice if lift else lattice[group.left_action_indices(g)], rotation).flatten()
                 for g, rotation in enumerate(rotations)]
        self.register_buffer('pulls', torch.stack(pulls), persistent=False)

    def kernel_bias(self):
        weight = self.weight[:, :, self.pulls].transpose(1, 2).reshape(
            self.fields * self.order, self.inputs * (1 if self.lift else self.order), *([self.kernel] * 3)
        )
        bias = self.bias.repeat_interleave(self.order) if self.bias is not None else None
        return weight, bias

    def forward(self, x):
        weight, bias = self.kernel_bias()
        return nn.functional.conv3d(x, weight, bias, padding=self.kernel // 2)

    @torch.no_grad()
    def export(self):
        weight, bias = self.kernel_bias()
        result = nn.Conv3d(weight.shape[1], weight.shape[0], self.kernel, padding=self.kernel // 2,
                           bias=bias is not None, device=weight.device, dtype=weight.dtype)
        result.weight.copy_(weight)
        if bias is not None:
            result.bias.copy_(bias)
        return result


class FieldNorm(nn.BatchNorm3d):
    """Per-field BN over the batch, orientation and voxel axes."""

    def __init__(self, fields, *, order=ORDER, **kwargs):
        super().__init__(fields, **kwargs)
        self.order = order

    def forward(self, x):
        batch, _, dx, dy, dz = x.shape
        return super().forward(x.reshape(batch, self.num_features, self.order * dx, dy, dz)).reshape_as(x)


class Downsample(nn.Module):
    def forward(self, x):
        if len(set(x.shape[-3:])) != 1:
            raise ValueError('Expected a cubic grid')
        size = x.shape[-1]
        if size < 2:
            return x
        if size % 2 == 0:
            return nn.functional.avg_pool3d(x, 2, stride=2)
        return nn.functional.avg_pool3d(x, 3, stride=2, padding=1, count_include_pad=False)


class Block(nn.Module):
    def __init__(self, inputs, outputs, transition, group_name='O'):
        super().__init__()
        self.pool = Downsample() if transition else nn.Identity()
        order = rotation_group(group_name)[0].order
        self.conv1 = CubeConv(inputs, outputs, group_name=group_name)
        self.bn1 = FieldNorm(outputs, order=order)
        self.conv2 = CubeConv(outputs, outputs, group_name=group_name)
        self.bn2 = FieldNorm(outputs, order=order)
        self.shortcut = (nn.Sequential(CubeConv(inputs, outputs, kernel=1, group_name=group_name), FieldNorm(outputs, order=order))
                         if transition else nn.Identity())

    def forward(self, x, trace=None, index=None):
        x = self.pool(x)
        hidden = self.bn1(self.conv1(x)).relu()
        if trace is not None:
            trace[f'branch.{index}'] = hidden
        return (self.bn2(self.conv2(hidden)) + self.shortcut(x)).relu()


class CubeResNet(nn.Module):
    def __init__(self, fields, blocks, classes, stem_pool=True, group_name='O'):
        super().__init__()
        if not fields or len(fields) != len(blocks) or min(*fields, *blocks) < 1:
            raise ValueError('Expected matching positive stage fields and block counts')
        self.fields, self.layout, self.classes = tuple(fields), tuple(blocks), tuple(classes)
        self.group_name = group_name
        self.order = rotation_group(group_name)[0].order
        self.stem = CubeConv(1, fields[0], lift=True, group_name=group_name)
        self.stem_bn = FieldNorm(fields[0], order=self.order)
        self.stem_pool = Downsample() if stem_pool else nn.Identity()
        self.blocks = nn.ModuleList()
        self.block_stages = []
        for stage, (width, count) in enumerate(zip(fields, blocks)):
            for i in range(count):
                transition = stage > 0 and i == 0
                self.blocks.append(Block(fields[stage - 1] if transition else width, width, transition, group_name))
                self.block_stages.append(stage)
        self.head = nn.Linear(fields[-1], len(classes))

    def stem_features(self, x):
        return self.stem_pool(self.stem_bn(self.stem(x)).relu())

    def classify(self, x):
        return self.head(x.reshape(len(x), self.fields[-1], self.order, -1).mean((2, 3)))

    def forward(self, x, trace=None):
        x = self.stem_features(x)
        if trace is not None:
            trace['stem'] = x
        for i, block in enumerate(self.blocks):
            x = block(x, trace, i)
            if trace is not None:
                trace[f'block.{i}'] = x
        return self.classify(x)

    def export(self):
        import copy
        result = copy.deepcopy(self).eval()
        for name, layer in list(result.named_modules()):
            if isinstance(layer, CubeConv):
                parent, _, key = name.rpartition('.')
                setattr(result.get_submodule(parent), key, layer.export())
        return result

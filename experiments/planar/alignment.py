"""Weight-only, representation-aware permutation matching for planar models."""
from __future__ import annotations
from dataclasses import dataclass

import torch
from torch import nn
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class LayerSpec:
    weight: str
    units: int
    inputs: int
    batch_norm: str | None
    bias: str | None = None


def _batch_norm_prefix(module_name, module):
    matches = [name for name, child in module.named_modules()
               if name and isinstance(child, nn.modules.batchnorm._BatchNorm)]
    if len(matches) != 1:
        raise ValueError(f"Expected one internal batch norm in {module_name}, got {matches}")
    return f"{module_name}.{matches[0]}"


def layer_specs(model, family):
    """Describe the seven permutable hidden layers in checkpoint coordinates."""
    if family == "cnn":
        convolutions = [(name, module) for name, module in model.named_modules()
                        if isinstance(module, nn.Conv2d)]
        batch_norms = [(name, module) for name, module in model.named_modules()
                       if isinstance(module, nn.BatchNorm2d)]
        if len(convolutions) != 6 or len(batch_norms) != 6:
            raise ValueError("Unexpected ordinary CNN layout")
        specs = [LayerSpec(f"{name}.weight", module.out_channels, module.in_channels,
                           batch_norms[index][0])
                 for index, (name, module) in enumerate(convolutions)]
    elif family == "eq":
        from escnn import nn as enn
        convolutions = [(name, module) for name, module in model.named_modules()
                        if isinstance(module, enn.R2Conv)]
        batch_norms = [(name, module) for name, module in model.named_modules()
                       if isinstance(module, enn.InnerBatchNorm)]
        if len(convolutions) != 6 or len(batch_norms) != 6:
            raise ValueError("Unexpected equivariant CNN layout")
        specs = []
        for index, (name, module) in enumerate(convolutions):
            outputs = len(module.out_type.representations)
            inputs = len(module.in_type.representations)
            expected = outputs * inputs
            if module.weights.numel() % expected:
                raise ValueError(f"Cannot block {name} weights by complete fields")
            specs.append(LayerSpec(f"{name}.weights", outputs, inputs,
                                   _batch_norm_prefix(*batch_norms[index])))
    else:
        raise ValueError(f"Unknown family: {family}")

    linear = [(name, module) for name, module in model.named_modules()
              if isinstance(module, nn.Linear)]
    batch_norm_1d = [(name, module) for name, module in model.named_modules()
                     if isinstance(module, nn.BatchNorm1d)]
    if len(linear) != 2 or len(batch_norm_1d) != 1:
        raise ValueError("Unexpected classifier layout")
    hidden_name, hidden = linear[0]
    if hidden.in_features != specs[-1].units:
        raise ValueError("Classifier input does not match the final field/channel count")
    specs.append(LayerSpec(f"{hidden_name}.weight", hidden.out_features, hidden.in_features,
                           batch_norm_1d[0][0], f"{hidden_name}.bias"))
    return specs, f"{linear[1][0]}.weight"


def _blocked(state, spec):
    value = state[spec.weight]
    expected = spec.units * spec.inputs
    if value.numel() % expected:
        raise ValueError(f"Unexpected shape for {spec.weight}: {tuple(value.shape)}")
    return value.reshape(spec.units, spec.inputs, -1)


def _permutable_bn_values(state, spec):
    if spec.batch_norm is None:
        return []
    prefix = spec.batch_norm + "."
    return [value for key, value in state.items()
            if key.startswith(prefix) and value.ndim == 1 and value.shape[0] == spec.units
            and value.is_floating_point()]


def match_permutations(reference, candidate, specs, final_weight, max_sweeps=50):
    """Coordinate-ascent matching; permutations map reference to candidate units."""
    permutations = [torch.arange(spec.units) for spec in specs]
    sweeps = 0
    for sweep in range(max_sweeps):
        changed = False
        order = list(range(len(specs)))
        if sweep % 2:
            order.reverse()
        for layer in order:
            spec = specs[layer]
            previous = torch.arange(spec.inputs) if layer == 0 else permutations[layer - 1]
            left = _blocked(reference, spec)
            right = _blocked(candidate, spec).index_select(1, previous)
            score = left.flatten(1) @ right.flatten(1).T

            if layer + 1 < len(specs):
                next_spec = specs[layer + 1]
                left_out = _blocked(reference, next_spec)
                right_out = _blocked(candidate, next_spec).index_select(0, permutations[layer + 1])
            else:
                left_out = reference[final_weight].reshape(-1, spec.units, 1)
                right_out = candidate[final_weight].reshape(-1, spec.units, 1)
            score += torch.einsum("oid,ojd->ij", left_out, right_out)

            for left_bn, right_bn in zip(_permutable_bn_values(reference, spec),
                                         _permutable_bn_values(candidate, spec)):
                score += torch.outer(left_bn, right_bn)
            if spec.bias is not None:
                score += torch.outer(reference[spec.bias], candidate[spec.bias])

            rows, columns = linear_sum_assignment(score.detach().cpu().numpy(), maximize=True)
            permutation = torch.empty(spec.units, dtype=torch.long)
            permutation[torch.as_tensor(rows)] = torch.as_tensor(columns)
            if not torch.equal(permutation, permutations[layer]):
                permutations[layer] = permutation
                changed = True
        sweeps = sweep + 1
        if not changed:
            break
    return permutations, sweeps


def apply_permutations(state, specs, final_weight, permutations):
    """Return a functionally equivalent state in the reference hidden-unit coordinates."""
    if len(specs) != len(permutations):
        raise ValueError("Need one permutation per hidden layer")
    aligned = {key: value.clone() for key, value in state.items()}
    for layer, (spec, permutation) in enumerate(zip(specs, permutations)):
        previous = torch.arange(spec.inputs) if layer == 0 else permutations[layer - 1]
        weight = _blocked(state, spec).index_select(0, permutation).index_select(1, previous)
        aligned[spec.weight] = weight.reshape_as(state[spec.weight])
        if spec.bias is not None:
            aligned[spec.bias] = state[spec.bias].index_select(0, permutation)
        if spec.batch_norm is not None:
            prefix = spec.batch_norm + "."
            for key, value in state.items():
                if key.startswith(prefix) and value.ndim == 1 and value.shape[0] == spec.units:
                    aligned[key] = value.index_select(0, permutation)
    aligned[final_weight] = state[final_weight].index_select(1, permutations[-1])
    return aligned


def align_state_dict(reference, candidate, model, family):
    specs, final_weight = layer_specs(model, family)
    permutations, sweeps = match_permutations(reference, candidate, specs, final_weight)
    aligned = apply_permutations(candidate, specs, final_weight, permutations)
    return aligned, {
        "method": "weight-only coordinate-ascent Hungarian matching",
        "equivariant_unit": "complete regular-representation field" if family == "eq" else "channel",
        "sweeps": sweeps,
        "permutations": [permutation.tolist() for permutation in permutations],
    }

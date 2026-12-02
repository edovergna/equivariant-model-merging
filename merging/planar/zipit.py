"""Activation-based ZipIt-style merging for planar specialist architectures.

Inspired by Stoica et al., "ZipIt! Merging Models from Different Tasks without
Training" (ICLR 2024), https://arxiv.org/abs/2305.03053. This is a compact
architecture-specific implementation, not a vendored copy of the reference.

The ordinary CNN is merged channel-wise.  The equivariant network is merged
field-wise: every coefficient in a merge/unmerge map acts on a complete
regular-representation field, so the resulting R2Conv layers remain
equivariant for either C4 or D4.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from experiments.planar.alignment import layer_specs


@dataclass(frozen=True)
class ZipMap:
    merge: torch.Tensor
    unmerge: torch.Tensor
    metadata: dict


def activation_module_names(family):
    """Modules whose outputs represent the seven permutable hidden layers."""
    if family == "cnn":
        return [*(f"blocks.{index}.2" for index in range(6)), "fully_net.2"]
    if family == "eq":
        return ["block1.3", *(f"block{index}.2" for index in range(2, 7)),
                "fully_net.2"]
    raise ValueError(f"Unknown model family: {family}")


def _as_observations(value, units, family):
    """Convert an activation to observations-by-units for correlation."""
    if hasattr(value, "tensor"):
        value = value.tensor
    value = value.detach()
    if value.ndim == 2:
        if value.shape[1] != units:
            raise ValueError(f"Expected {units} hidden units, got {tuple(value.shape)}")
        return value
    if value.ndim != 4:
        raise ValueError(f"Unsupported activation shape: {tuple(value.shape)}")
    if family == "cnn":
        if value.shape[1] != units:
            raise ValueError(f"Expected {units} CNN channels, got {tuple(value.shape)}")
        return value.permute(0, 2, 3, 1).reshape(-1, units)
    group_order = value.shape[1] // units
    if group_order < 2 or group_order * units != value.shape[1]:
        raise ValueError(f"Expected {units} complete regular fields, got {tuple(value.shape)}")
    return value.reshape(value.shape[0], units, group_order, *value.shape[2:]).permute(
        0, 2, 3, 4, 1).reshape(-1, units)


class ActivationCollector:
    """Collect corresponding post-nonlinearity activations from two models."""
    def __init__(self, models, family, units, samples_per_batch=4096,
                 module_names=None):
        if len(models) != 2 or samples_per_batch < 1:
            raise ValueError("ZipIt requires two models and a positive sample cap")
        self.models = models
        self.family = family
        self.units = units
        self.samples_per_batch = samples_per_batch
        self.values = [[None] * len(units) for _ in models]
        self.sums = [torch.zeros(2 * size, dtype=torch.float64) for size in units]
        self.products = [torch.zeros(2 * size, 2 * size, dtype=torch.float64)
                         for size in units]
        self.counts = [0] * len(units)
        self.handles = []
        names = activation_module_names(family) if module_names is None else module_names
        if len(names) != len(units):
            raise ValueError("Need one activation module per hidden layer")
        for model_index, model in enumerate(models):
            modules = dict(model.named_modules())
            for layer, name in enumerate(names):
                if name not in modules:
                    raise ValueError(f"Missing activation module {name}")
                self.handles.append(modules[name].register_forward_hook(
                    self._hook(model_index, layer)))

    def _hook(self, model_index, layer):
        def save(_module, _inputs, output):
            self.values[model_index][layer] = _as_observations(
                output, self.units[layer], self.family)
        return save

    @torch.inference_mode()
    def add(self, images):
        for model in self.models:
            model(images)
        for layer, units in enumerate(self.units):
            left, right = (self.values[index][layer] for index in range(2))
            if left is None or right is None or left.shape != right.shape:
                raise RuntimeError(f"Failed to collect corresponding layer {layer} activations")
            count = min(len(left), self.samples_per_batch)
            # Even spacing is deterministic and samples all images/spatial regions.
            indices = torch.linspace(0, len(left) - 1, count, device=left.device).long()
            joint = torch.cat((left.index_select(0, indices),
                               right.index_select(0, indices)), dim=1).float()
            self.sums[layer] += joint.sum(0).double().cpu()
            self.products[layer] += (joint.T @ joint).double().cpu()
            self.counts[layer] += count
            self.values[0][layer] = self.values[1][layer] = None

    def correlations(self):
        result = []
        for total, product, count in zip(self.sums, self.products, self.counts):
            if count < 2:
                raise ValueError("Need at least two activation observations")
            covariance = (product - torch.outer(total, total) / count) / (count - 1)
            scale = covariance.diag().clamp_min(0).sqrt()
            correlation = covariance / torch.outer(scale, scale).clamp_min(1e-12)
            correlation.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            correlation.clamp_(-1.0, 1.0)
            result.append(correlation)
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def collect_correlations(models, family, units, loader, device, max_examples,
                         samples_per_batch=4096, rotations=True,
                         module_names=None, input_actions=None):
    """Estimate joint activation correlations on a deterministic calibration set."""
    if max_examples < 2:
        raise ValueError("Need at least two calibration examples")
    collector = ActivationCollector(models, family, units, samples_per_batch,
                                    module_names)
    seen = 0
    try:
        for images, _ in loader:
            remaining = max_examples - seen
            if remaining <= 0:
                break
            images = images[:remaining].to(device)
            actions = input_actions
            if actions is None:
                turns = range(4) if rotations else range(1)
                actions = [lambda value, turn=turn: torch.rot90(
                    value, turn, (-2, -1)) for turn in turns]
            for action in actions:
                collector.add(action(images))
            seen += len(images)
    finally:
        collector.close()
    if seen < max_examples:
        raise ValueError(f"Requested {max_examples} calibration examples, found {seen}")
    return collector.correlations(), seen


def match_zipit(correlation, alpha=0.3, beta=0.125):
    """Greedily zip 2d correlated features into d clusters.

    Complete-link similarity prevents a repeatedly merged cluster from hiding a
    weak member. ``alpha`` penalizes reusing clusters, while ``beta`` limits the
    number of merges initially made wholly within either source model.
    """
    if correlation.ndim != 2 or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("Correlation must be square")
    total = correlation.shape[0]
    if total % 2:
        raise ValueError("Two source models must have equal feature dimensions")
    if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
        raise ValueError("alpha and beta must lie in [0, 1]")
    width = total // 2
    clusters = [{index} for index in range(total)]
    similarities = correlation.clone().double()
    similarities.fill_diagonal_(-torch.inf)
    within_budget = [int((width // 2) * beta + 1e-9)] * 2
    within_used = [0, 0]
    origins = torch.cat((torch.zeros(width, dtype=torch.long),
                         torch.ones(width, dtype=torch.long)))
    history = []

    while len(clusters) > width:
        allowed = similarities.clone()
        for origin in range(2):
            if within_used[origin] >= within_budget[origin]:
                selected = origins == origin
                allowed[selected[:, None] & selected[None, :]] = -torch.inf
        flat = allowed.argmax().item()
        row, column = divmod(flat, len(clusters))
        if not torch.isfinite(allowed[row, column]):
            raise RuntimeError("No admissible ZipIt merge remains")
        if column < row:
            row, column = column, row
        same_origin = origins[row].item() >= 0 and origins[row] == origins[column]
        if same_origin:
            within_used[origins[row].item()] += 1
        history.append(dict(
            similarity=float(similarities[row, column]),
            left=sorted(clusters[row]), right=sorted(clusters[column]),
            within_model=bool(same_origin),
        ))
        clusters[row] |= clusters[column]
        updated = torch.minimum(similarities[row], similarities[column]) * alpha
        similarities[row] = updated
        similarities[:, row] = updated
        keep = torch.ones(len(clusters), dtype=torch.bool)
        keep[column] = False
        similarities = similarities[keep][:, keep]
        similarities[row, row] = -torch.inf
        clusters.pop(column)
        if origins[row] != origins[column]:
            origins[row] = -1
        origins = origins[keep]

    unmerge = torch.zeros(total, width, dtype=torch.float64)
    for column, members in enumerate(clusters):
        unmerge[list(members), column] = 1.0
    merge = (unmerge / unmerge.sum(0, keepdim=True)).T
    metadata = dict(
        alpha=alpha, beta=beta, source_width=width,
        within_model_merges=within_used,
        cross_or_mixed_merges=sum(not item["within_model"] for item in history),
        mean_selected_correlation=(sum(item["similarity"] for item in history) / len(history)),
        cluster_sizes=[len(cluster) for cluster in clusters],
        history=history,
    )
    return ZipMap(merge.float(), unmerge.float(), metadata)


def _merge_weight(left, right, merge, previous_unmerge, shape):
    outputs, inputs = merge.shape[0], previous_unmerge.shape[1]
    left = left.reshape(outputs, inputs, -1)
    right = right.reshape(outputs, inputs, -1)
    merge_left, merge_right = merge.chunk(2, dim=1)
    unmerge_left, unmerge_right = previous_unmerge.chunk(2, dim=0)
    value = torch.einsum("oi,ikd,kj->ojd", merge_left, left, unmerge_left)
    value += torch.einsum("oi,ikd,kj->ojd", merge_right, right, unmerge_right)
    return value.reshape(shape)


def merge_state_dicts(left, right, model, family, maps):
    """Zip two state dictionaries using layer merge and unmerge maps."""
    if left.keys() != right.keys():
        raise ValueError("Endpoint state dictionaries have different keys")
    specs, final_weight = layer_specs(model, family)
    if len(maps) != len(specs):
        raise ValueError("Need one ZipIt map per hidden layer")
    merged = {key: value.clone() for key, value in left.items()}
    device = left[specs[0].weight].device
    previous_unmerge = torch.cat((torch.eye(specs[0].inputs, device=device),
                                  torch.eye(specs[0].inputs, device=device)), dim=0)
    for spec, zip_map in zip(specs, maps):
        merge = zip_map.merge.to(device=device, dtype=left[spec.weight].dtype)
        unmerge = zip_map.unmerge.to(device=device, dtype=left[spec.weight].dtype)
        if merge.shape != (spec.units, 2 * spec.units):
            raise ValueError(f"Invalid merge shape for {spec.weight}: {tuple(merge.shape)}")
        if previous_unmerge.shape != (2 * spec.inputs, spec.inputs):
            raise ValueError(f"Invalid input unmerge shape for {spec.weight}")
        merged[spec.weight] = _merge_weight(
            left[spec.weight], right[spec.weight], merge, previous_unmerge,
            left[spec.weight].shape,
        )
        if spec.bias is not None:
            merged[spec.bias] = merge @ torch.cat((left[spec.bias], right[spec.bias]))
        if spec.batch_norm is not None:
            prefix = spec.batch_norm + "."
            for key, value in left.items():
                if (key.startswith(prefix) and value.ndim == 1
                        and value.shape[0] == spec.units and value.is_floating_point()):
                    merged[key] = merge.to(value.dtype) @ torch.cat((value, right[key]))
                    if key.endswith("running_var"):
                        merged[key].clamp_(min=0.0)
        previous_unmerge = unmerge

    output_left, output_right = previous_unmerge.chunk(2, dim=0)
    merged[final_weight] = 0.5 * (
        left[final_weight] @ output_left.to(left[final_weight].dtype)
        + right[final_weight] @ output_right.to(right[final_weight].dtype)
    )
    final_bias = final_weight.removesuffix("weight") + "bias"
    if final_bias in merged:
        merged[final_bias] = 0.5 * (left[final_bias] + right[final_bias])
    return merged


@torch.inference_mode()
def recalibrate_batch_norm(model, loader, device, max_examples, rotations=True,
                           input_actions=None):
    """Re-estimate all BN running statistics without changing learned values."""
    batch_norms = [module for module in model.modules()
                   if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    if not batch_norms:
        return 0
    momenta = [module.momentum for module in batch_norms]
    for module in batch_norms:
        module.reset_running_stats()
        module.momentum = None
    model.train()
    seen = 0
    try:
        for images, _ in loader:
            remaining = max_examples - seen
            if remaining <= 0:
                break
            images = images[:remaining].to(device)
            if len(images) < 2:
                continue
            actions = input_actions
            if actions is None:
                turns = range(4) if rotations else range(1)
                actions = [lambda value, turn=turn: torch.rot90(
                    value, turn, (-2, -1)) for turn in turns]
            for action in actions:
                model(action(images))
            seen += len(images)
    finally:
        for module, momentum in zip(batch_norms, momenta):
            module.momentum = momentum
    if seen < max_examples:
        raise ValueError(f"Requested {max_examples} BN examples, found {seen}")
    return seen

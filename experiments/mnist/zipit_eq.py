"""Phase-aware and unconstrained ZipIt controls for C4-regular MNIST models."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from experiments.mnist.zipit import ZipMap, _merge_weight


class ExpandedEquivariantCNN(nn.Module):
    """Pure-tensor form of SteerableCNN using expanded R2Conv filters.

    Tied BatchNorm3d preserves regular-field structure. Untied BatchNorm2d is
    used by the intentionally unconstrained channel-wise control.
    """
    def __init__(self, fields, kernels, paddings, tied_batch_norm=True):
        super().__init__()
        self.fields = tuple(fields)
        self.tied_batch_norm = tied_batch_norm
        channels = [4 * field for field in fields]
        inputs = [1, *channels[:-1]]
        self.convs = nn.ModuleList([
            nn.Conv2d(inp, out, kernel, padding=padding, bias=False)
            for inp, out, kernel, padding in zip(inputs, channels, kernels, paddings)
        ])
        if tied_batch_norm:
            self.batch_norms = nn.ModuleList([nn.BatchNorm3d(field) for field in fields])
        else:
            self.batch_norms = nn.ModuleList([nn.BatchNorm2d(channel) for channel in channels])
        self.relus = nn.ModuleList([nn.ReLU(inplace=False) for _ in fields])
        self.fully_net = nn.Sequential(
            nn.Linear(fields[-1], 64), nn.BatchNorm1d(64),
            nn.ELU(inplace=False), nn.Linear(64, 10),
        )
        self.register_buffer("mask", torch.empty(0))
        self.register_buffer("pool1_filter", torch.empty(0))
        self.register_buffer("pool2_filter", torch.empty(0))
        self.register_buffer("pool3_filter", torch.empty(0))

    def _batch_norm(self, index, value):
        if not self.tied_batch_norm:
            return self.batch_norms[index](value)
        batch, _, height, width = value.shape
        value = value.reshape(batch, self.fields[index], 4, height, width)
        return self.batch_norms[index](value).reshape(batch, 4 * self.fields[index],
                                                       height, width)

    @staticmethod
    def _pool(value, kernel, stride, padding):
        return F.conv2d(value, kernel, stride=stride, padding=padding,
                        groups=value.shape[1])

    def forward(self, value):
        value = value * self.mask
        for index, (conv, relu) in enumerate(zip(self.convs, self.relus)):
            value = relu(self._batch_norm(index, conv(value)))
            if index == 1:
                value = self._pool(value, self.pool1_filter, 2, 2)
            elif index == 3:
                value = self._pool(value, self.pool2_filter, 2, 2)
        value = self._pool(value, self.pool3_filter, 1, 0)
        batch, _, height, width = value.shape
        value = value.reshape(batch, self.fields[-1], 4, height, width).max(2).values
        return self.fully_net(value.flatten(1))


def _copy_batch_norm(source, target, repeat=1):
    with torch.no_grad():
        for name in ("weight", "bias", "running_mean", "running_var"):
            value = getattr(source, name).detach()
            if repeat != 1:
                value = value.repeat_interleave(repeat)
            getattr(target, name).copy_(value)
        target.num_batches_tracked.copy_(source.num_batches_tracked)


def expand_equivariant_model(model, tied_batch_norm=True):
    """Expand a loaded SteerableCNN into an equivalent pure-tensor model."""
    from experiments.mnist.models import KERNELS, PADDINGS

    previous = model.training
    model.eval()
    convolutions = [model.block1[1], model.block2[0], model.block3[0],
                    model.block4[0], model.block5[0], model.block6[0]]
    inner_norms = [model.block1[2], model.block2[1], model.block3[1],
                   model.block4[1], model.block5[1], model.block6[1]]
    fields = [len(conv.out_type.representations) for conv in convolutions]
    expanded = ExpandedEquivariantCNN(fields, KERNELS, PADDINGS, tied_batch_norm)
    with torch.no_grad():
        expanded.mask = model.block1[0].mask.detach().clone()
        for target, source in zip(expanded.convs, convolutions):
            target.weight.copy_(source.filter.detach())
        for target, source in zip(expanded.batch_norms, inner_norms):
            internal = next(module for module in source.modules()
                            if isinstance(module, nn.BatchNorm3d))
            _copy_batch_norm(internal, target, repeat=1 if tied_batch_norm else 4)
        expanded.pool1_filter = model.pool1[0].filter.detach().clone()
        expanded.pool2_filter = model.pool2[0].filter.detach().clone()
        expanded.pool3_filter = model.pool3.filter.detach().clone()
        expanded.fully_net[0].load_state_dict(model.fully_net[0].state_dict())
        _copy_batch_norm(model.fully_net[1], expanded.fully_net[1])
        expanded.fully_net[3].load_state_dict(model.fully_net[3].state_dict())
    expanded.train(previous)
    return expanded


@dataclass(frozen=True)
class PhaseZipMap:
    field_merge: torch.Tensor
    field_unmerge: torch.Tensor
    channel_merge: torch.Tensor
    channel_unmerge: torch.Tensor
    metadata: dict


class PhaseCorrelationCollector:
    """Accumulate all four relative C4 field correlations plus hidden units."""
    def __init__(self, models, fields, samples_per_batch=512):
        if len(models) != 2 or samples_per_batch < 1:
            raise ValueError("Need two models and a positive sample cap")
        self.models = models
        self.fields = tuple(fields)
        self.samples_per_batch = samples_per_batch
        self.values = [[None] * 7 for _ in models]
        self.sums = [torch.zeros(2 * field, dtype=torch.float64) for field in fields]
        self.squares = [torch.zeros(2 * field, dtype=torch.float64) for field in fields]
        self.products = [torch.zeros(4, 2 * field, 2 * field, dtype=torch.float64)
                         for field in fields]
        self.counts = [0] * len(fields)
        self.hidden_sum = torch.zeros(128, dtype=torch.float64)
        self.hidden_product = torch.zeros(128, 128, dtype=torch.float64)
        self.hidden_count = 0
        self.handles = []
        names = [*(f"relus.{index}" for index in range(6)), "fully_net.2"]
        for model_index, model in enumerate(models):
            modules = dict(model.named_modules())
            for layer, name in enumerate(names):
                self.handles.append(modules[name].register_forward_hook(
                    self._hook(model_index, layer)))

    def _hook(self, model_index, layer):
        def save(_module, _inputs, output):
            self.values[model_index][layer] = output.detach()
        return save

    @torch.inference_mode()
    def add(self, images):
        for model in self.models:
            model(images)
        for layer, fields in enumerate(self.fields):
            observations = []
            for model_index in range(2):
                value = self.values[model_index][layer]
                batch, channels, height, width = value.shape
                if channels != 4 * fields:
                    raise ValueError(f"Unexpected regular-field activation {tuple(value.shape)}")
                value = value.reshape(batch, fields, 4, height, width).permute(
                    0, 3, 4, 1, 2).reshape(-1, fields, 4)
                observations.append(value)
            count = min(len(observations[0]), self.samples_per_batch)
            indices = torch.linspace(0, len(observations[0]) - 1, count,
                                     device=images.device).long()
            joint = torch.cat([value.index_select(0, indices)
                               for value in observations], dim=1).float()
            self.sums[layer] += joint.sum((0, 2)).double().cpu()
            self.squares[layer] += joint.square().sum((0, 2)).double().cpu()
            for phase in range(4):
                product = torch.einsum("nig,njg->ij", joint,
                                       joint.roll(phase, dims=2))
                self.products[layer][phase] += product.double().cpu()
            self.counts[layer] += count * 4

        hidden = torch.cat((self.values[0][6], self.values[1][6]), dim=1).float()
        self.hidden_sum += hidden.sum(0).double().cpu()
        self.hidden_product += (hidden.T @ hidden).double().cpu()
        self.hidden_count += len(hidden)
        self.values = [[None] * 7 for _ in self.models]

    def correlations(self):
        phase_results = []
        for total, squares, products, count in zip(
                self.sums, self.squares, self.products, self.counts):
            variance = (squares - total.square() / count) / (count - 1)
            scale = variance.clamp_min(0).sqrt()
            denominator = torch.outer(scale, scale).clamp_min(1e-12)
            covariances = (products - torch.outer(total, total)[None] / count) / (count - 1)
            correlations = covariances / denominator[None]
            correlations.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            correlations.clamp_(-1.0, 1.0)
            phase_results.append(correlations)
        count = self.hidden_count
        covariance = (self.hidden_product
                      - torch.outer(self.hidden_sum, self.hidden_sum) / count) / (count - 1)
        scale = covariance.diag().clamp_min(0).sqrt()
        hidden = covariance / torch.outer(scale, scale).clamp_min(1e-12)
        hidden.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        hidden.clamp_(-1.0, 1.0)
        return phase_results, hidden

    def close(self):
        for handle in self.handles:
            handle.remove()


def collect_phase_correlations(models, loader, device, max_examples,
                               samples_per_batch=512, rotations=True):
    collector = PhaseCorrelationCollector(models, models[0].fields,
                                          samples_per_batch)
    seen = 0
    try:
        for images, _ in loader:
            remaining = max_examples - seen
            if remaining <= 0:
                break
            images = images[:remaining].to(device)
            for turn in (range(4) if rotations else range(1)):
                collector.add(torch.rot90(images, turn, (-2, -1)))
            seen += len(images)
    finally:
        collector.close()
    if seen < max_examples:
        raise ValueError(f"Requested {max_examples} calibration examples, found {seen}")
    phase, hidden = collector.correlations()
    return phase, hidden, seen


def match_phase_zipit(correlations, alpha=0.3, beta=0.125):
    """Zip 2F regular fields into F clusters with a C4 phase per member.

    ``correlations[q, i, j]`` compares field i with field j cyclically shifted
    by q. The resulting channel maps are intertwiners of the C4 regular action.
    """
    if correlations.ndim != 3 or correlations.shape[0] != 4:
        raise ValueError("Expected four C4 phase-correlation matrices")
    total = correlations.shape[1]
    if correlations.shape[2] != total or total % 2:
        raise ValueError("Phase correlations must describe two equal-width models")
    if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
        raise ValueError("alpha and beta must lie in [0, 1]")
    width = total // 2
    clusters = [{index: 0} for index in range(total)]
    penalties = [1.0] * total
    within_budget = [int((width // 2) * beta + 1e-9)] * 2
    within_used = [0, 0]
    history = []

    def score(left, right):
        best_score, best_phase = -float("inf"), 0
        for relative in range(4):
            values = [correlations[(right_phase + relative - left_phase) % 4,
                                   left_index, right_index].item()
                      for left_index, left_phase in left.items()
                      for right_index, right_phase in right.items()]
            value = min(values)
            if value > best_score:
                best_score, best_phase = value, relative
        return best_score, best_phase

    while len(clusters) > width:
        choice = None
        for left in range(len(clusters)):
            left_origins = {index // width for index in clusters[left]}
            for right in range(left + 1, len(clusters)):
                right_origins = {index // width for index in clusters[right]}
                same = (len(left_origins) == len(right_origins) == 1
                        and left_origins == right_origins)
                if same and within_used[next(iter(left_origins))] >= within_budget[
                        next(iter(left_origins))]:
                    continue
                raw, phase = score(clusters[left], clusters[right])
                ranked = raw * penalties[left] * penalties[right]
                if choice is None or ranked > choice[0]:
                    choice = (ranked, raw, phase, left, right, same)
        if choice is None:
            raise RuntimeError("No admissible phase-aware ZipIt merge remains")
        _, raw, phase, left, right, same = choice
        left_members, right_members = clusters[left], clusters[right]
        if same:
            origin = next(iter({index // width for index in left_members}))
            within_used[origin] += 1
        history.append(dict(
            similarity=raw, relative_phase=phase,
            left=sorted(left_members), right=sorted(right_members),
            within_model=bool(same),
        ))
        left_members.update({index: (member_phase + phase) % 4
                             for index, member_phase in right_members.items()})
        penalties[left] *= penalties[right] * alpha
        clusters.pop(right)
        penalties.pop(right)

    field_unmerge = torch.zeros(total, width)
    channel_unmerge = torch.zeros(4 * total, 4 * width)
    for output, members in enumerate(clusters):
        for source, phase in members.items():
            field_unmerge[source, output] = 1.0
            for source_channel in range(4):
                merged_channel = (source_channel + phase) % 4
                channel_unmerge[4 * source + source_channel,
                                4 * output + merged_channel] = 1.0
    field_merge = (field_unmerge / field_unmerge.sum(0, keepdim=True)).T
    channel_merge = (channel_unmerge / channel_unmerge.sum(0, keepdim=True)).T
    metadata = dict(
        alpha=alpha, beta=beta, source_width=width,
        within_model_merges=within_used,
        cross_or_mixed_merges=sum(not item["within_model"] for item in history),
        mean_selected_correlation=sum(item["similarity"] for item in history) / len(history),
        nonzero_phase_merges=sum(item["relative_phase"] != 0 for item in history),
        cluster_sizes=[len(cluster) for cluster in clusters], history=history,
    )
    return PhaseZipMap(field_merge, field_unmerge, channel_merge,
                       channel_unmerge, metadata)


def pooled_unmerge_from_channels(channel_unmerge, fields):
    """Approximate a field map after unconstrained channels pass through max pooling."""
    blocks = channel_unmerge.reshape(2, fields, 4, fields, 4)
    return blocks.sum((2, 4)).reshape(2 * fields, fields) / 4.0


def merge_expanded_models(left, right, conv_maps, hidden_map, tied_batch_norm):
    """Merge two expanded models using channel maps and a hidden-unit map."""
    if left.fields != right.fields or left.tied_batch_norm != tied_batch_norm:
        raise ValueError("Expanded endpoint structures differ")
    merged = copy.deepcopy(left)
    device = left.convs[0].weight.device
    previous = torch.cat((torch.eye(1, device=device),
                          torch.eye(1, device=device)), dim=0)
    with torch.no_grad():
        for index, zip_map in enumerate(conv_maps):
            channel_map = (zip_map if isinstance(zip_map, ZipMap) else
                           ZipMap(zip_map.channel_merge, zip_map.channel_unmerge, {}))
            target = merged.convs[index].weight
            channel_merge = channel_map.merge.to(device=device, dtype=target.dtype)
            channel_unmerge = channel_map.unmerge.to(device=device, dtype=target.dtype)
            target.copy_(_merge_weight(
                left.convs[index].weight, right.convs[index].weight,
                channel_merge, previous, target.shape,
            ))
            if tied_batch_norm:
                field_merge = zip_map.field_merge.to(device)
                for name in ("weight", "bias", "running_mean", "running_var"):
                    a, b = getattr(left.batch_norms[index], name), getattr(right.batch_norms[index], name)
                    getattr(merged.batch_norms[index], name).copy_(field_merge @ torch.cat((a, b)))
            else:
                for name in ("weight", "bias", "running_mean", "running_var"):
                    a, b = getattr(left.batch_norms[index], name), getattr(right.batch_norms[index], name)
                    getattr(merged.batch_norms[index], name).copy_(
                        channel_merge @ torch.cat((a, b)))
            previous = channel_unmerge

        if tied_batch_norm:
            pooled_previous = conv_maps[-1].field_unmerge.to(device)
        else:
            pooled_previous = pooled_unmerge_from_channels(previous, left.fields[-1])
        hidden_weight = merged.fully_net[0].weight
        hidden_merge = hidden_map.merge.to(device=device, dtype=hidden_weight.dtype)
        hidden_unmerge = hidden_map.unmerge.to(device=device, dtype=hidden_weight.dtype)
        hidden_weight.copy_(_merge_weight(
            left.fully_net[0].weight, right.fully_net[0].weight,
            hidden_merge, pooled_previous, hidden_weight.shape,
        ))
        hidden_bias = hidden_merge @ torch.cat(
            (left.fully_net[0].bias, right.fully_net[0].bias))
        merged.fully_net[0].bias.copy_(hidden_bias)
        for name in ("weight", "bias", "running_mean", "running_var"):
            a, b = getattr(left.fully_net[1], name), getattr(right.fully_net[1], name)
            getattr(merged.fully_net[1], name).copy_(hidden_merge @ torch.cat((a, b)))
        out_left, out_right = hidden_unmerge.chunk(2, dim=0)
        merged.fully_net[3].weight.copy_(0.5 * (
            left.fully_net[3].weight @ out_left
            + right.fully_net[3].weight @ out_right))
        merged.fully_net[3].bias.copy_(0.5 * (
            left.fully_net[3].bias + right.fully_net[3].bias))
    return merged

#!/usr/bin/env python3
"""Whole-field spherical/CNN ZipIt adapters, controls, and gradual prefix sweeps.

Internal group alignment is the identity. Raw maps implement M W^oplus U with
ReLU. Corrected maps use affine E=M T, C=T^-1 U and the explicit activation
E ReLU(C z); replacing that activation by ordinary ReLU would be incorrect.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("S2CNN_CACHE", str(ROOT / ".cache/spherical_mnist/fourier"))
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / ".cache/spherical_mnist/cupy"))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from common.runtime import write_json
from models import build, REVISION
from data import prepare, project, rotations, digest


def channel_mix(matrix, value):
    return torch.einsum("oc,bc...->bo...", matrix, value)


class Stage(nn.Module):
    def __init__(self, linear, input_shape, transform="none", activation=True, normalization=None):
        super().__init__()
        self.linear = linear
        self.input_shape = tuple(input_shape)
        self.transform = transform
        self.activation = activation
        self.normalization = normalization if normalization is not None else nn.Identity()

    def before(self, value):
        if self.transform == "integrate":
            from s2cnn import so3_integrate

            return so3_integrate(value)
        if self.transform == "flatten":
            return value.flatten(1)
        return value

    def pre(self, value):
        return self.linear(self.normalization(self.before(value)))

    def forward(self, value):
        value = self.pre(value)
        return value.relu() if self.activation else value


def weight(layer):
    if hasattr(layer, "kernel"):
        return layer.kernel.permute(1, 0, 2) * layer.scaling
    return layer.weight


def bias(layer):
    return (
        layer.bias.flatten()
        if layer.bias is not None
        else weight(layer).new_zeros(weight(layer).shape[0])
    )


@torch.no_grad()
def set_weight(layer, value, offset):
    if hasattr(layer, "kernel"):
        layer.kernel.copy_(value.permute(1, 0, 2) / layer.scaling)
        layer.bias.copy_(offset.reshape_as(layer.bias))
    else:
        layer.weight.copy_(value)
        layer.bias.copy_(offset)


def new_linear(template, inputs, outputs):
    if hasattr(template, "kernel"):
        result = type(template)(inputs, outputs, template.b_in, template.b_out, template.grid)
    elif isinstance(template, nn.Conv2d):
        assert template.padding == (0, 0) and template.groups == 1
        result = nn.Conv2d(inputs, outputs, template.kernel_size, template.stride, bias=True)
    else:
        result = nn.Linear(inputs, outputs)
    return result.to(device=weight(template).device, dtype=weight(template).dtype)


@torch.no_grad()
def stack(model, family, bandwidth, fold_bn=True):
    stages = []
    if family == "s2cnn":
        convolutions = list(model.convolutional)[::2]
        for index, layer in enumerate(convolutions):
            shape = (layer.nfeature_in,) + (2 * layer.b_in,) * (2 if index == 0 else 3)
            stages.append(Stage(copy.deepcopy(layer), shape))
        widths = [64, 64, 32]
        for index, (normalization, layer) in enumerate(zip(model.linear[::3], model.linear[1::3])):
            layer = copy.deepcopy(layer)
            if fold_bn:
                gain = normalization.weight / (normalization.running_var + normalization.eps).sqrt()
                shift = normalization.bias - gain * normalization.running_mean
                original = layer.weight.clone()
                layer.weight.mul_(gain[None])
                layer.bias.add_(original @ shift)
            shape = (64,) + (2 * convolutions[-1].b_out,) * 3 if index == 0 else (widths[index],)
            stages.append(
                Stage(
                    layer,
                    shape,
                    "integrate" if index == 0 else "none",
                    index < 2,
                    None if fold_bn else copy.deepcopy(normalization),
                )
            )
    else:
        size = 2 * bandwidth
        for layer in list(model.feature_layer)[::2]:
            stages.append(Stage(copy.deepcopy(layer), (layer.in_channels, size, size)))
            size = (size - layer.kernel_size[0]) // layer.stride[0] + 1
        stages.append(
            Stage(
                copy.deepcopy(model.out_layer),
                (model.feature_layer[2].out_channels, size, size),
                "flatten",
                False,
            )
        )
    return nn.Sequential(*stages).eval()


class FieldMap(nn.Module):
    """Affine source reconstruction and averaging, constant over spatial/group axes."""

    def __init__(self, spec, mode="raw"):
        super().__init__()
        self.spec, self.mode = spec, mode
        self.units = spec["units"]
        clusters = spec["clusters"]
        total, merged = 2 * self.units, len(clusters)
        assignment = torch.empty(total, dtype=torch.long)
        averaging = torch.zeros(merged, total)
        affected = []
        for row, members in enumerate(clusters):
            assignment[members] = row
            averaging[row, members] = 1 / len(members)
            if len(members) > 1:
                affected.extend(members)
        if "merge_matrix" in spec:
            if mode != "raw":
                raise ValueError("Official merge coefficients are used only by the raw baseline")
            averaging = torch.as_tensor(spec["merge_matrix"], dtype=torch.float32)
            assert averaging.shape == (merged, total)
        center, gain = torch.zeros(total), torch.ones(total)
        if mode == "corrected":
            center[affected] = torch.as_tensor(spec["mean"])[affected]
            measured = torch.as_tensor(spec["std"])[affected]
            gain[affected] = torch.where(measured >= 1e-6, measured, torch.ones_like(measured))
        self.register_buffer("assignment", assignment)
        self.register_buffer("averaging", averaging)
        self.register_buffer("center", center)
        self.register_buffer("gain", gain)
        self.register_buffer("encoder", averaging / gain[None])
        self.register_buffer("decoder", F.one_hot(assignment, merged).float() * gain[:, None])
        if "decoder_matrix" in spec:
            if mode != "raw":
                raise ValueError("Dense reconstruction maps require native raw ReLU")
            decoder = torch.as_tensor(spec["decoder_matrix"], dtype=torch.float32)
            if decoder.shape != (total, merged) or not torch.isfinite(decoder).all():
                raise ValueError("Invalid dense field decoder")
            self.decoder.copy_(decoder)

    def encode(self, value):
        shape = (1, -1) + (1,) * (value.ndim - 2)
        return channel_mix(self.encoder, value - self.center.reshape(shape))

    def decode(self, value):
        shape = (1, -1) + (1,) * (value.ndim - 2)
        return channel_mix(self.decoder, value) + self.center.reshape(shape)

    def activate(self, value):
        if self.mode == "raw":
            return value.relu()
        return self.encode(self.decode(value).relu())


def map_spec(units, clusters, mean=None, std=None):
    return {
        "units": units,
        "clusters": clusters,
        "mean": [0.0] * (2 * units) if mean is None else list(mean),
        "std": [1.0] * (2 * units) if std is None else list(std),
    }


def input_spec(units):
    return map_spec(units, [[i, units + i] for i in range(units)])


def concatenation_spec(units):
    return map_spec(units, [[i] for i in range(2 * units)])


@torch.no_grad()
def merged_normalization(left, right, mapping):
    if isinstance(left, nn.Identity) and isinstance(right, nn.Identity):
        return nn.Identity()
    if not isinstance(left, nn.BatchNorm1d) or not isinstance(right, nn.BatchNorm1d):
        raise ValueError("This adapter supports paired evaluation BatchNorm1d only")
    if mapping.mode != "raw" or left.eps != right.eps:
        raise ValueError("Explicit BN propagation belongs to the raw baseline")
    result = nn.BatchNorm1d(mapping.averaging.shape[0], eps=left.eps).to(mapping.averaging.device)
    # Official implementation uses M for all four quantities; the paper writes
    # M squared for variance. The reset step replaces these running statistics.
    for name in ("weight", "bias", "running_mean", "running_var"):
        getattr(result, name).copy_(
            mapping.averaging @ torch.cat((getattr(left, name), getattr(right, name)))
        )
    result.num_batches_tracked.copy_(
        torch.maximum(left.num_batches_tracked, right.num_batches_tracked)
    )
    return result.eval()


class CompactStage(Stage):
    def __init__(self, linear, template, mapping):
        super().__init__(linear, template.input_shape, template.transform, template.activation)
        self.mapping = mapping

    def forward(self, value):
        value = self.pre(value)
        return self.mapping.activate(value) if self.activation else value


@torch.no_grad()
def compose(left, right, previous, following, initialize=True):
    template = left.linear
    factor = math.prod(left.input_shape[1:]) if left.transform == "flatten" else 1
    inputs, outputs = previous.decoder.shape[1] * factor, following.encoder.shape[0]
    layer = new_linear(template, inputs, outputs)
    if initialize:
        result = torch.zeros_like(weight(layer), dtype=torch.float64)
        constant = torch.zeros(2 * following.units, device=result.device)
        closure_error = 0.0
        for origin, source in enumerate((left, right)):
            wi = weight(source.linear)
            ei = following.encoder[:, origin * following.units : (origin + 1) * following.units]
            ci = previous.decoder[origin * previous.units : (origin + 1) * previous.units]
            original_shape = wi.shape
            wi = wi.reshape(original_shape[0], previous.units, -1)
            transported = torch.einsum("oa,aik,ij->ojk", ei.double(), wi.double(), ci.double())
            result.add_(transported.reshape_as(result))
            mu = previous.center[origin * previous.units : (origin + 1) * previous.units]
            if mu.abs().max() == 0:
                response = bias(source.linear)
            else:
                x = mu.reshape((1, -1) + (1,) * (len(source.input_shape) - 1)).expand(
                    1, *source.input_shape
                )
                actual = source.pre(x)
                response = actual.flatten(2).mean(-1)[0] if actual.ndim > 2 else actual[0]
                closure_error = max(
                    closure_error,
                    float(
                        (actual - response.reshape((1, -1) + (1,) * (actual.ndim - 2))).abs().max()
                    ),
                )
                if closure_error > 2e-4 * max(1.0, float(actual.abs().max())):
                    raise RuntimeError(f"Constant-input response is not constant: {closure_error}")
            constant[origin * following.units : (origin + 1) * following.units] = response
        offset = following.encoder.double() @ (constant.double() - following.center.double())
        set_weight(layer, result, offset)
    else:
        closure_error = None
    stage = CompactStage(layer, left, following)
    stage.normalization = merged_normalization(left.normalization, right.normalization, previous)
    return stage, closure_error


class MergedClassifier(nn.Module):
    def __init__(self, sources, specs, depth, mode, initialize=True, separate_heads=False):
        super().__init__()
        self.depth, self.mode, self.specs = depth, mode, specs
        self.separate_heads = separate_heads
        self.class_counts = [weight(source[-1].linear).shape[0] for source in sources]
        self.class_ids = None
        if not 0 <= depth <= len(specs):
            raise ValueError("Depth must lie between zero and the number of hidden stages")
        self.prefix = nn.ModuleList()
        self.closure_errors = []
        device = weight(sources[0][0].linear).device
        previous = FieldMap(input_spec(sources[0][0].input_shape[0])).to(device)
        for index in range(depth):
            following = FieldMap(specs[index], mode).to(device)
            stage, error = compose(
                sources[0][index], sources[1][index], previous, following, initialize
            )
            self.prefix.append(stage)
            self.closure_errors.append(error)
            previous = following
        if depth == len(specs) and not separate_heads:
            assert self.class_counts[0] == self.class_counts[1]
            final = FieldMap(input_spec(self.class_counts[0])).to(device)
            self.head, error = compose(sources[0][-1], sources[1][-1], previous, final, initialize)
            self.closure_errors.append(error)
            self.tails = nn.ModuleList()
            self.boundary = None
        else:
            self.head = None
            self.boundary = previous
            self.tails = nn.ModuleList([copy.deepcopy(source[depth:]) for source in sources])

    def forward(self, value):
        for stage in self.prefix:
            value = stage(value)
        if self.head is not None:
            return self.head(value)
        branches = self.boundary.decode(value).split(self.boundary.units, 1)
        outputs = [tail(branch) for tail, branch in zip(self.tails, branches)]
        return torch.cat(outputs, 1) if self.separate_heads else sum(outputs) / 2


def nested_clusters(correlation, widths, alpha=0.3, beta=1.0):
    """Complete-link ZipIt path; alpha discourages reuse, beta limits within-source merges."""
    total = len(correlation)
    units = total // 2
    clusters = [[i] for i in range(total)]
    origins = [0] * units + [1] * units
    similarity = correlation.clone().double()
    similarity.fill_diagonal_(-torch.inf)
    used, budget = [0, 0], int((units // 2) * beta)
    snapshots, history = {}, []
    while True:
        if len(clusters) in widths:
            snapshots[len(clusters)] = copy.deepcopy(clusters)
        if len(clusters) <= min(widths):
            break
        allowed = similarity.clone()
        for origin in (0, 1):
            if used[origin] >= budget:
                selected = torch.tensor([o == origin for o in origins])
                allowed[selected[:, None] & selected[None, :]] = -torch.inf
        flat = int(allowed.argmax())
        row, column = divmod(flat, len(clusters))
        if not torch.isfinite(allowed[row, column]):
            raise RuntimeError("No admissible cluster pair remains")
        row, column = sorted((row, column))
        same = origins[row] >= 0 and origins[row] == origins[column]
        if same:
            used[origins[row]] += 1
        history.append(
            {
                "left": clusters[row].copy(),
                "right": clusters[column].copy(),
                "score": float(similarity[row, column]),
                "within_source": same,
            }
        )
        clusters[row] += clusters[column]
        updated = torch.minimum(similarity[row], similarity[column]) * alpha
        similarity[row], similarity[:, row] = updated.clone(), updated.clone()
        keep = torch.arange(len(clusters)) != column
        similarity = similarity[keep][:, keep]
        similarity[row, row] = -torch.inf
        origins[row] = origins[row] if same else -1
        origins.pop(column)
        clusters.pop(column)
    return snapshots, history


def observations(value, seed, maximum=1024):
    if value.ndim == 2:
        return value.detach().double().cpu()
    generator = torch.Generator().manual_seed(seed)
    count = min(maximum, len(value) * math.prod(value.shape[2:]))
    batch = torch.randint(len(value), (count,), generator=generator)
    if value.ndim == 5:
        import lie_learn.spaces.S3 as S3

        size = value.shape[2]
        probabilities = torch.as_tensor(S3.quadrature_weights(size // 2)).double()
        beta = torch.multinomial(
            probabilities / probabilities.sum(), count, replacement=True, generator=generator
        )
        alpha, gamma = torch.randint(size, (2, count), generator=generator)
        site = (beta * size + alpha) * size + gamma
    else:
        site = torch.randint(math.prod(value.shape[2:]), (count,), generator=generator)
    return (
        value.flatten(2)[batch.to(value.device), :, site.to(value.device)].detach().double().cpu()
    )


@torch.inference_mode()
def collect(sources, images, batch_size, max_depth=None):
    stats = [
        dict(
            count=0,
            pre_sum=torch.zeros(2 * weight(s.linear).shape[0], dtype=torch.float64),
            pre_product=torch.zeros(
                2 * weight(s.linear).shape[0], 2 * weight(s.linear).shape[0], dtype=torch.float64
            ),
            post_sum=torch.zeros(2 * weight(s.linear).shape[0], dtype=torch.float64),
            post_product=torch.zeros(
                2 * weight(s.linear).shape[0], 2 * weight(s.linear).shape[0], dtype=torch.float64
            ),
        )
        for s in list(sources[0][:-1])[:max_depth]
    ]
    for batch_number, x in enumerate(images.split(batch_size)):
        sampled = []
        for source in sources:
            values, value = [], x
            for index, stage in enumerate(list(source[:-1])[: len(stats)]):
                pre = stage.pre(value)
                values.append(observations(pre, 20261027 + batch_number * 100 + index))
                value = pre.relu()
            sampled.append(values)
        for index, record in enumerate(stats):
            joint = torch.cat([v[index] for v in sampled], 1)
            record["count"] += len(joint)
            for name, value in (("pre", joint), ("post", joint.relu())):
                record[f"{name}_sum"] += value.sum(0)
                record[f"{name}_product"] += value.T @ value
    result = []
    for record in stats:
        count = record["count"]
        mean = record["pre_sum"] / count
        variance = record["pre_product"].diag() / count - mean.square()
        correlations, scales = [], []
        for name in ("post", "pre"):
            covariance = (
                record[f"{name}_product"] / count
                - torch.outer(record[f"{name}_sum"], record[f"{name}_sum"]) / count**2
            )
            scale = covariance.diag().clamp_min(0).sqrt()
            corr = covariance / torch.outer(scale, scale).clamp_min(1e-20)
            correlations.append(corr.nan_to_num().clamp(-1, 1))
            scales.append(scale)
        # Pearson correlation is undefined for a constant post-ReLU feature.
        # Fall back to preactivation correlation for these pairs, rather than
        # assigning true duplicate dead features a score of zero.
        missing = (scales[0][:, None] <= 1e-12) | (scales[0][None, :] <= 1e-12)
        corr = torch.where(missing, correlations[1], correlations[0])
        both_constant = (scales[1][:, None] <= 1e-12) & (scales[1][None, :] <= 1e-12)
        equal_constant = torch.isclose(mean[:, None], mean[None, :], atol=1e-10, rtol=1e-10)
        corr = torch.where(both_constant & equal_constant, torch.ones_like(corr), corr)
        corr += correlations[1] * 1e-8
        result.append(
            {
                "mean": mean.tolist(),
                "std": variance.clamp_min(0).sqrt().tolist(),
                "correlation": corr,
                "post_covariance": (
                    record["post_product"] / count
                    - torch.outer(record["post_sum"], record["post_sum"]) / count**2
                ),
                "pre_covariance": record["pre_product"] / count - torch.outer(mean, mean),
                "post_mean": (record["post_sum"] / count).tolist(),
                "observations": count,
            }
        )
    return result


def fitted_field_specs(reference, statistics, strength):
    """Fit channel matrices shared at every orientation; SO(3) axes are intact."""
    from common.reconstruction import fit_decoder

    result = copy.deepcopy(reference)
    for i, record in enumerate(statistics):
        original = FieldMap(reference[i])
        mean = torch.as_tensor(record["post_mean"], dtype=torch.float64)
        moment = record["post_covariance"].double() + torch.outer(mean, mean)
        m, u, details = fit_decoder(moment, original.decoder, strength, ridge=1e-4)
        result[i]["merge_matrix"] = m.tolist()
        result[i]["decoder_matrix"] = u.tolist()
        result[i]["reconstruction_fit"] = details
        torch.testing.assert_close(m @ u, torch.eye(len(m), dtype=m.dtype), atol=1e-8, rtol=1e-8)
    return result


@torch.no_grad()
def fitted_field_checks(device):
    """Dense native transport, partial execution, reload and spectral SO(3) checks."""
    from s2cnn import SO3Convolution, so3_near_identity_grid
    from s2cnn.soft.so3_rotation import so3_rotation

    torch.manual_seed(511)
    grid = so3_near_identity_grid(n_alpha=4, n_beta=1, n_gamma=4)
    sources = [
        nn.Sequential(
            Stage(SO3Convolution(2, 4, 3, 3, grid), (2, 6, 6, 6)),
            Stage(SO3Convolution(4, 4, 3, 3, grid), (4, 6, 6, 6)),
            Stage(nn.Linear(4, 5), (4, 6, 6, 6), transform="integrate", activation=False),
        )
        .to(device)
        .eval()
        for _ in range(2)
    ]
    references = [input_spec(4), input_spec(4)]
    statistics = []
    for _ in range(2):
        x = torch.randn(100, 8, dtype=torch.float64)
        mean = x.mean(0)
        statistics.append(
            dict(
                post_mean=mean.tolist(), post_covariance=x.T @ x / len(x) - torch.outer(mean, mean)
            )
        )
    rows = []
    for strength in (0.0, 0.5, 1.0):
        specs = fitted_field_specs(references, statistics, strength)
        for spec in specs:
            mapping = FieldMap(spec).to(device)
            for decoder, width in ((True, 4), (False, 8)):
                value = torch.randn(2, width, 6, 6, 6, device=device)
                operation = mapping.decode if decoder else mapping.encode
                actual = operation(so3_rotation(value, 0.2, 0.4, 0.3))
                expected = so3_rotation(operation(value), 0.2, 0.4, 0.3)
                torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
                rows.append(
                    dict(
                        strength=strength,
                        decoder=decoder,
                        max_so3_commutator=float((actual - expected).abs().max()),
                    )
                )
        images = torch.randn(2, 2, 6, 6, 6, device=device)
        for depth in (1, 2):
            model = (
                MergedClassifier(sources, specs, depth, "raw", separate_heads=True)
                .to(device)
                .eval()
            )
            literal = reference_forward(sources, specs, depth, "raw", images, separate_heads=True)
            torch.testing.assert_close(model(images), literal, atol=6e-4, rtol=5e-4)
            clone = (
                MergedClassifier(
                    sources, specs, depth, "raw", initialize=False, separate_heads=True
                )
                .to(device)
                .eval()
            )
            clone.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(model(images), clone(images), atol=1e-6, rtol=1e-5)
    return dict(passed=True, fields_only=True, checks=rows)


def load_experiment(family, device, calibration_examples, fold_bn=True):
    paths = [
        ROOT / f"results/spherical_mnist/classification/{family}/seed_{seed}/best.pt"
        for seed in (0, 1)
    ]
    saved = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    config = saved[0]["config"]
    for key in ("bandwidth", "split_seed", "validation_size", "evaluation_seed", "augmentation"):
        assert saved[1]["config"][key] == config[key], key
    assert all(p["metadata"]["upstream_revision"] == REVISION for p in saved)
    models = []
    for payload in saved:
        model, _ = build(family, config["bandwidth"])
        model.load_state_dict(payload["state_dict"], strict=True)
        models.append(model.to(device).eval())
    source, train_ids, cached, cache_path = prepare(config)
    for path in paths:
        with np.load(path.parent / "split_indices.npz") as split:
            np.testing.assert_array_equal(split["train"], train_ids)
            np.testing.assert_array_equal(split["validation"], cached["base_ids"])
    calibration_ids = train_ids[:calibration_examples]
    assert len(calibration_ids) == calibration_examples
    assert not np.intersect1d(calibration_ids, cached["base_ids"]).size
    rng = torch.Generator().manual_seed(20261028)
    views = []
    for ids in np.array_split(calibration_ids, max(1, math.ceil(len(calibration_ids) / 32))):
        raw = source.data[ids].to(device)
        views.append(
            project(raw, config["bandwidth"], rotations(len(ids), rng))
            .float()
            .div(255)
            .unsqueeze(1)
        )
    calibration = torch.cat(views)
    loader = DataLoader(
        TensorDataset(cached["images"][:, :, None], cached["labels"]),
        batch_size=config["batch_size"],
    )
    sources = [
        stack(model, family, config["bandwidth"], fold_bn=fold_bn).to(device) for model in models
    ]
    protocol = {
        "family": family,
        "bandwidth": config["bandwidth"],
        "source_checkpoints": [str(p) for p in paths],
        "source_sha256": [digest(p) for p in paths],
        "validation_cache": str(cache_path),
        "calibration_examples": calibration_examples,
        "validation_examples": len(cached["labels"]),
        "calibration_rotation_seed": 20261028,
        "calibration_uses_labels": False,
        "test_evaluated": False,
        "reference_check": "Normwise compact/literal agreement: RMS <= 1e-3 + 1e-3 * reference RMS; maximum <= 1e-3 + 2e-3 * reference maximum. Exact-copy checks retain atol=1e-3/rtol=5e-4. TF32 disabled; float64 parameter transport into native float32 kernels.",
        "upstream_revision": REVISION,
        "code_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        "representation": "S2 input; SO(3) scalar group fields. Identity internal orientation alignment; every coefficient acts on a complete field.",
        "nonlinearity": "Raw: native ReLU. Corrected: explicit E ReLU(C z), E=M T, C=T^-1 U. All affine statistics are shared over group/spatial axes and estimated on natural-source preactivations.",
        "matching": "Post-ReLU Haar-weighted sampled correlations; undefined constant-feature correlations fall back to preactivation correlation (equal constant preactivations score one); 1e-8 preactivation tie-break; complete-link alpha=.3 beta=1.0; one nested path per layer shared by raw/corrected and all prefix depths.",
        "normalization": "Evaluation BatchNorm exactly folded into following linear; no recalibration or training.",
        "pooling": "Original normalized SO(3) integration retained. CNN uses original flatten order.",
        "numerics": "Sampled/spectral SO(3) discretization and nonlinear aliasing remain; report paired-view consistency rather than claiming exact full-network invariance.",
    }
    return (
        models,
        sources,
        config,
        calibration,
        loader,
        calibration_ids,
        cached["base_ids"],
        protocol,
    )


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    outputs, labels = [], []
    for images, y in loader:
        value = images.to(device).float().div(255)
        outputs.append(model(value.flatten(0, 1)).reshape(len(images), 2, 10).cpu())
        labels.append(y)
    logits, truth = torch.cat(outputs), torch.cat(labels)
    probabilities = logits.softmax(-1)
    return {
        "rotated_accuracy": float((logits[:, 1].argmax(-1) == truth).float().mean()),
        "unrotated_accuracy": float((logits[:, 0].argmax(-1) == truth).float().mean()),
        "rotated_cross_entropy": float(F.cross_entropy(logits[:, 1], truth)),
        "probability_invariance_error": float(
            (probabilities[:, 0] - probabilities[:, 1]).square().sum(-1).mean()
        ),
        "examples": len(truth),
    }, logits.numpy()


@torch.inference_mode()
def permute(sources, seed=71):
    result = copy.deepcopy(sources)
    generator = torch.Generator().manual_seed(seed)
    previous = torch.arange(sources[0].input_shape[0])
    permutations = []
    for index, (original, transformed) in enumerate(zip(sources, result)):
        w = weight(original.linear)
        if isinstance(original.normalization, nn.BatchNorm1d):
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(transformed.normalization, name).copy_(
                    getattr(original.normalization, name)[previous]
                )
        current = (
            torch.randperm(len(w), generator=generator)
            if index < len(sources) - 1
            else torch.arange(len(w))
        )
        if original.transform == "flatten":
            pixels = math.prod(original.input_shape[1:])
            columns = (previous[:, None] * pixels + torch.arange(pixels)).flatten()
        else:
            columns = previous
        set_weight(transformed.linear, w[current][:, columns], bias(original.linear)[current])
        if index < len(sources) - 1:
            permutations.append(current)
        previous = current
    return result, permutations


def oracle_specs(source, permutations=None):
    specs = []
    for index, stage in enumerate(source[:-1]):
        units = weight(stage.linear).shape[0]
        inverse = torch.argsort(permutations[index]) if permutations else torch.arange(units)
        specs.append(map_spec(units, [[i, units + int(inverse[i])] for i in range(units)]))
    return specs


def paths_to_specs(statistics, ratios):
    result, metadata = {}, []
    for record in statistics:
        units = len(record["mean"]) // 2
        widths = sorted({math.ceil(2 * units * ratio) for ratio in ratios}, reverse=True)
        snapshots, history = nested_clusters(record["correlation"], widths)
        for ratio in ratios:
            width = math.ceil(2 * units * ratio)
            result.setdefault(ratio, []).append(
                map_spec(units, snapshots[width], record["mean"], record["std"])
            )
        metadata.append(
            {
                "observations": record["observations"],
                "mean": record["mean"],
                "std": record["std"],
                "correlation": record["correlation"].tolist(),
                "snapshots": snapshots,
                "history": history,
            }
        )
    return result, metadata


@torch.inference_mode()
def reference_forward(sources, specs, depth, mode, images, separate_heads=False):
    """Literal source operations with an affine preactivation projection at each zipped node."""
    device = images.device
    mapping = FieldMap(input_spec(sources[0][0].input_shape[0])).to(device)
    value = images
    for index in range(depth):
        if isinstance(sources[0][index].normalization, nn.BatchNorm1d):
            norm = merged_normalization(
                sources[0][index].normalization, sources[1][index].normalization, mapping
            )
            normalized = norm(sources[0][index].before(value))
            branches = mapping.decode(normalized).split(mapping.units, 1)
            pre = torch.cat([source[index].linear(x) for source, x in zip(sources, branches)], 1)
        else:
            branches = mapping.decode(value).split(mapping.units, 1)
            pre = torch.cat([source[index].pre(x) for source, x in zip(sources, branches)], 1)
        mapping = FieldMap(specs[index], mode).to(device)
        value = mapping.activate(mapping.encode(pre))
    if (
        depth == len(specs)
        and not separate_heads
        and isinstance(sources[0][-1].normalization, nn.BatchNorm1d)
    ):
        norm = merged_normalization(
            sources[0][-1].normalization, sources[1][-1].normalization, mapping
        )
        value = norm(sources[0][-1].before(value))
        branches = mapping.decode(value).split(mapping.units, 1)
        return sum(source[-1].linear(x) for source, x in zip(sources, branches)) / 2
    branches = mapping.decode(value).split(mapping.units, 1)
    outputs = [source[depth:](x) for source, x in zip(sources, branches)]
    return torch.cat(outputs, 1) if separate_heads else sum(outputs) / 2


def reference_agreement(actual, expected):
    # Deep affine corrections can be ill-conditioned. Use a normwise test for
    # the two floating-point evaluation orders and retain the measured error.
    # Exact-source controls above keep their stricter elementwise tolerances.
    difference = (actual - expected).double()
    rms = float(difference.square().mean().sqrt())
    reference_rms = float(expected.double().square().mean().sqrt())
    maximum = float(difference.abs().max())
    reference_max = float(expected.abs().max())
    result = {
        "max_absolute_error": maximum,
        "relative_rms_error": rms / max(reference_rms, 1e-30),
        "max_error_over_reference_max": maximum / max(reference_max, 1e-30),
        "reference_rms": reference_rms,
    }
    if rms > 1e-3 + 1e-3 * reference_rms or maximum > 1e-3 + 2e-3 * reference_max:
        raise RuntimeError(f"Compact execution disagrees with literal source operations: {result}")
    return result


def save_bundle(path, model, family, bandwidth):
    torch.save(
        {
            "format": "spherical-field-zipit-v2",
            "fold_bn": not any(isinstance(m, nn.BatchNorm1d) for m in model.modules()),
            "family": family,
            "bandwidth": bandwidth,
            "depth": model.depth,
            "mode": model.mode,
            "specs": model.specs,
            "separate_heads": model.separate_heads,
            "class_counts": model.class_counts,
            "class_ids": model.class_ids,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        path,
    )


def load_bundle(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] in ("spherical-field-zipit-v1", "spherical-field-zipit-v2")
    templates = []
    for classes in payload.get("class_counts", [10, 10]):
        model, _ = build(payload["family"], payload["bandwidth"], num_classes=classes)
        templates.append(
            stack(
                model, payload["family"], payload["bandwidth"], fold_bn=payload.get("fold_bn", True)
            ).to(device)
        )
    result = MergedClassifier(
        templates,
        payload["specs"],
        payload["depth"],
        payload["mode"],
        initialize=False,
        separate_heads=payload.get("separate_heads", False),
    )
    result.class_ids = payload.get("class_ids")
    result.load_state_dict(payload["state_dict"], strict=True)
    return result.to(device).eval()


@torch.inference_mode()
def adapter_checks(device):
    """Exercise different widths, scaling, biases, nonlinearities, and flatten order."""
    torch.manual_seed(71)
    results = []
    for family, bandwidth in (("s2cnn", 8), ("cnn", 30)):
        models = [build(family, bandwidth)[0].to(device).eval() for _ in range(2)]
        # Nontrivial BN statistics ensure input-side folding is actually checked.
        for model in models:
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm1d):
                    layer.running_mean.normal_()
                    layer.running_var.uniform_(0.3, 2)
                    layer.weight.uniform_(0.5, 1.5)
                    layer.bias.normal_()
        sources = [stack(model, family, bandwidth).to(device) for model in models]
        images = torch.randn(2, 1, 2 * bandwidth, 2 * bandwidth, device=device)
        for native, staged in zip(models, sources):
            torch.testing.assert_close(staged(images), native(images), atol=3e-4, rtol=3e-4)
        specs = []
        for stage in sources[0][:-1]:
            units = weight(stage.linear).shape[0]
            # Include a within-source cluster as well as cross-source clusters.
            clusters = [[i, units + i] for i in range(units)]
            if units >= 3:
                clusters = [[0, 1], [units, units + 1]] + clusters[2:]
            specs.append(
                map_spec(
                    units,
                    clusters,
                    torch.randn(2 * units).tolist(),
                    torch.rand(2 * units).add(0.5).tolist(),
                )
            )
        for mode in ("raw", "corrected"):
            for depth in sorted({1, len(specs)}):
                merged = MergedClassifier(sources, specs, depth, mode).to(device).eval()
                actual = merged(images)
                literal = reference_forward(sources, specs, depth, mode, images)
                torch.testing.assert_close(actual, literal, atol=6e-4, rtol=5e-4)
                results.append(
                    {
                        "family": family,
                        "mode": mode,
                        "depth": depth,
                        "compact_vs_literal_max_error": float((actual - literal).abs().max()),
                        "constant_closure_max_error": max(e or 0 for e in merged.closure_errors),
                    }
                )
        # Continuous SO(3) action commutes with whole-field affine maps. Test the
        # spectral operator at low bandwidth; do not assume ReLU has no aliasing.
        if family == "s2cnn":
            from s2cnn.soft.so3_rotation import so3_rotation

            mapping = FieldMap(specs[0], "corrected").to(device)
            value = torch.randn(2, mapping.decoder.shape[1], 6, 6, 6, device=device)
            actual = mapping.decode(so3_rotation(value, 0.2, 0.4, 0.3))
            expected = so3_rotation(mapping.decode(value), 0.2, 0.4, 0.3)
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    print(
        "PASS: BatchNorm folding, native kernels/scaling, affine bias closure, raw/corrected compact vs literal, SO(3) field-map commutation",
        flush=True,
    )
    return results


@torch.inference_mode()
def controls(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    adapter = adapter_checks(args.device)
    models, sources, config, calibration, loader, train, val, protocol = load_experiment(
        args.family, args.device, args.calibration_examples
    )
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=val)
    val_images, _ = next(iter(loader))
    probe = torch.cat((calibration[:4], val_images[:4, 1].to(args.device).float().div(255)), 0)
    report = {"protocol": protocol, "adapter_checks": adapter, "controls": [], "passed": False}
    write_json(args.output_dir / "summary.json", report)
    for native, staged in zip(models, sources):
        torch.testing.assert_close(staged(probe), native(probe), atol=4e-4, rtol=3e-4)
    original = sources[0](probe)
    transformed, permutations = permute(sources[0])
    torch.testing.assert_close(transformed(probe), original, atol=5e-4, rtol=3e-4)
    for case, second, plans in (
        ("duplicate", copy.deepcopy(sources[0]), None),
        ("permuted_copy", transformed, permutations),
    ):
        paired = [sources[0], second]
        statistics = collect(paired, calibration, config["batch_size"])
        automatic, _ = paths_to_specs(statistics, [0.5, 1.0])
        oracle = oracle_specs(sources[0], plans)
        for spec, stat in zip(oracle, statistics):
            spec["mean"], spec["std"] = stat["mean"], stat["std"]
        for method, specs in (("oracle", oracle), ("automatic", automatic[0.5])):
            for mode in ("raw", "corrected"):
                for depth in sorted({1, min(3, len(specs)), len(specs)}):
                    merged = MergedClassifier(paired, specs, depth, mode).to(args.device).eval()
                    prediction = merged(probe)
                    torch.testing.assert_close(prediction, original, atol=1e-3, rtol=5e-4)
                    # Coordinate transport must also preserve rotated-input predictions.
                    rotated = probe.roll(config["bandwidth"] // 2, -1)
                    torch.testing.assert_close(
                        merged(rotated), sources[0](rotated), atol=1e-3, rtol=5e-4
                    )
                    record = {
                        "case": case,
                        "matching": method,
                        "mode": mode,
                        "depth": depth,
                        "max_prediction_error": float((prediction - original).abs().max()),
                        "constant_closure_max_error": max(e or 0 for e in merged.closure_errors),
                    }
                    report["controls"].append(record)
                    print(json.dumps(record), flush=True)
                    write_json(args.output_dir / "summary.json", report)
        # Lossless concatenation must preserve the ensemble for the whole graph.
        concatenated = (
            MergedClassifier(paired, automatic[1.0], len(oracle), "raw").to(args.device).eval()
        )
        torch.testing.assert_close(concatenated(probe), original, atol=1e-3, rtol=5e-4)
    # Serialization is tested on the actual trained, independently seeded model.
    statistics = collect(sources, calibration, config["batch_size"])
    specs, _ = paths_to_specs(statistics, [0.5])
    for mode in ("raw", "corrected"):
        merged = MergedClassifier(sources, specs[0.5], len(specs[0.5]), mode).to(args.device).eval()
        literal = reference_forward(sources, specs[0.5], len(specs[0.5]), mode, probe)
        numerical = reference_agreement(merged(probe), literal)
        report.setdefault("independent_reference_checks", {})[mode] = numerical
        print("independent_reference", mode, numerical, flush=True)
        write_json(args.output_dir / "summary.json", report)
        path = args.output_dir / f"reload_{mode}.pt"
        save_bundle(path, merged, args.family, config["bandwidth"])
        restored = load_bundle(path, args.device)
        torch.testing.assert_close(restored(probe), merged(probe), atol=1e-4, rtol=1e-5)
    report["passed"] = True
    write_json(args.output_dir / "summary.json", report)
    write_json(
        args.output_dir / "complete.json",
        {"passed": True, "controls": len(report["controls"]), "protocol": protocol},
    )
    print(
        "PASS: trained duplicate/permuted-copy controls, automatic/oracle matching, partial/full depth, concatenation, strict bundle reload",
        flush=True,
    )


@torch.inference_mode()
def sweep(args):
    control = json.loads((args.controls_dir / "complete.json").read_text())
    if not control["passed"] or control["protocol"]["family"] != args.family:
        raise RuntimeError("Matching family controls must pass before a sweep")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models, sources, config, calibration, loader, train, val, protocol = load_experiment(
        args.family, args.device, args.calibration_examples
    )
    assert protocol["source_sha256"] == control["protocol"]["source_sha256"]
    # A changed adapter must pass controls again, rather than reusing old gates.
    assert protocol["code_sha256"]["merging.py"] == control["protocol"]["code_sha256"]["merging.py"]
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=val)
    report = {
        "protocol": {
            **protocol,
            "controls_dir": str(args.controls_dir),
            "ratios_of_combined_width": args.ratios,
            "depth_definition": "Number of zipped hidden layers; S2CNN has 7 convolutions + 2 classifier hidden layers, CNN has 2 convolutions. Final class logits are averaged.",
            "evaluation": "Exploratory full validation sweep; all variants reported, no test evaluation or label fitting.",
        },
        "originals": [],
        "variants": {},
    }
    started = time.perf_counter()
    arrays = {}
    native_predictions = []
    for seed, model in enumerate(models):
        metric, prediction = evaluate(model, loader, args.device)
        report["originals"].append(metric)
        arrays[f"source{seed}"] = prediction
        native_predictions.append(prediction)
    statistics = collect(sources, calibration, config["batch_size"])
    paths, matching = paths_to_specs(statistics, args.ratios + [1.0])
    write_json(args.output_dir / "matching.json", matching)
    hidden = len(statistics)
    depths = [1, 3, 5, 7, hidden] if args.family == "s2cnn" else [1, hidden]
    depths = sorted(set(depths))
    report["protocol"]["depths"] = depths
    cases = [("ensemble", 0, 1.0, "raw"), ("concatenation_control", hidden, 1.0, "raw")]
    cases += [
        (f"depth{depth}__ratio{ratio:g}__{mode}", depth, ratio, mode)
        for ratio in args.ratios
        for depth in depths
        for mode in ("raw", "corrected")
    ]
    probe = calibration[:4]
    reference_ensemble = (
        torch.from_numpy(native_predictions[0]) + torch.from_numpy(native_predictions[1])
    ) / 2
    lines = [
        f"# Spherical MNIST {args.family}: whole-field merging",
        "",
        "Same-task seeds 0/1. Identity internal orientation alignment. Training-only matching; all 5000 validation images in fixed rotated/nonrotated views; no test evaluation.",
        "",
        "Raw uses native ReLU; corrected uses the explicit affine-wrapped activation. Width ratios refer to the combined two-source width. Depth counts convolution and classifier hidden layers. Source BatchNorm is folded exactly at evaluation.",
        "",
        "| Model | Zipped depth | Width ratio | Rotated accuracy | Unrotated accuracy | Rotated CE | Rotation consistency error | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, metric in enumerate(report["originals"]):
        parameters = sum(p.numel() for p in models[seed].parameters())
        lines.append(
            f"| Original seed {seed} | 0 | — | {metric['rotated_accuracy']:.4%} | {metric['unrotated_accuracy']:.4%} | {metric['rotated_cross_entropy']:.5f} | {metric['probability_invariance_error']:.6g} | {parameters} |"
        )
    for name, depth, ratio, mode in cases:
        model = MergedClassifier(sources, paths[ratio], depth, mode).to(args.device).eval()
        before = time.perf_counter()
        metric, prediction = evaluate(model, loader, args.device)
        metric.update(
            depth=depth,
            mode=mode,
            ratio_of_combined_width=ratio,
            widths=[len(s["clusters"]) for s in paths[ratio][:depth]],
            parameters=sum(p.numel() for p in model.parameters()),
            evaluation_seconds=time.perf_counter() - before,
            constant_closure_max_error=max((e or 0 for e in model.closure_errors), default=0.0),
        )
        if ratio == 1.0:
            torch.testing.assert_close(
                torch.from_numpy(prediction), reference_ensemble, atol=2e-3, rtol=8e-4
            )
        literal = reference_forward(sources, paths[ratio], depth, mode, probe)
        metric["compact_vs_literal_probe"] = reference_agreement(model(probe), literal)
        path = args.output_dir / "checkpoints" / f"{name}.pt"
        path.parent.mkdir(exist_ok=True)
        save_bundle(path, model, args.family, config["bandwidth"])
        restored = load_bundle(path, args.device)
        torch.testing.assert_close(restored(probe), model(probe), atol=1e-4, rtol=1e-5)
        metric.update(
            checkpoint=str(path), checkpoint_bytes=path.stat().st_size, reload_passed=True
        )
        arrays[name] = prediction
        report["variants"][name] = metric
        lines.append(
            f"| {name} | {depth} | {ratio:g} | {metric['rotated_accuracy']:.4%} | {metric['unrotated_accuracy']:.4%} | {metric['rotated_cross_entropy']:.5f} | {metric['probability_invariance_error']:.6g} | {metric['parameters']} |"
        )
        print(name, json.dumps(metric), flush=True)
        write_json(args.output_dir / "summary.json", report)
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        del model, restored
    report["elapsed_seconds"] = time.perf_counter() - started
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    write_json(args.output_dir / "summary.json", report)
    write_json(
        args.output_dir / "complete.json",
        {
            "variants": len(report["variants"]),
            "elapsed_seconds": report["elapsed_seconds"],
            "test_evaluated": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "controls", "sweep"))
    parser.add_argument("--family", choices=("s2cnn", "cnn"), default="s2cnn")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--controls-dir", type=Path)
    parser.add_argument("--calibration-examples", type=int)
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.9375, 0.875, 0.75, 0.5])
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(71)
    if args.command == "check":
        print(json.dumps(adapter_checks(args.device), indent=2))
    else:
        if args.output_dir is None or (args.command == "sweep" and args.controls_dir is None):
            parser.error("--output-dir and (for sweep) --controls-dir are required")
        if any(not 0.5 <= r < 1.0 for r in args.ratios):
            parser.error("Sweep ratios must be >= .5 and < 1")
        args.calibration_examples = args.calibration_examples or (
            256 if args.command == "controls" else 1024
        )
        (controls if args.command == "controls" else sweep)(args)


if __name__ == "__main__":
    main()

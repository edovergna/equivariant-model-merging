"""Calibration-based matching, compatible alignment, and ZipIt field compression."""

import copy
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from coordinate_maps import identity, transport_model
from runtime import predict


@torch.inference_mode()
def collect_graph(
    models, loader, device, atoms_per_batch=64, input_components=False, preactivations=False
):
    """Paired source activations at residual, normalization, and FFN-hidden nodes."""
    features, handles = [{}, {}], []
    rng = torch.Generator().manual_seed(20261021)
    selection = None
    group_order = models[0].net.group.G

    def hook(which, name, pre=False):
        def capture(module, inputs, output=None):
            value = inputs[0] if pre else output
            value = value.index_select(0, selection.to(value.device)).reshape(
                len(selection), group_order, -1
            )
            features[which].setdefault(name, []).append(value.detach().float().cpu())

        return capture

    for which, model in enumerate(models):
        model.to(device).eval()
        if input_components:
            handles.append(model.net.x_embedder.register_forward_hook(hook(which, "embedding")))
            handles.append(model.net.ape.register_forward_hook(hook(which, "position")))
        for i, layer in enumerate(model.net.layers):
            if i == 0:
                handles.append(
                    layer.norm1.register_forward_pre_hook(hook(which, "residual/0", True))
                )
            handles.append(layer.norm1.register_forward_hook(hook(which, f"norm1/{i}")))
            handles.append(layer.norm2.register_forward_pre_hook(hook(which, f"middle/{i}", True)))
            handles.append(layer.norm2.register_forward_hook(hook(which, f"norm2/{i}")))
            if preactivations:
                handles.append(layer.linear1.register_forward_hook(hook(which, f"prehidden/{i}")))
            handles.append(
                layer.linear2.register_forward_pre_hook(hook(which, f"hidden/{i}", True))
            )
            handles.append(layer.register_forward_hook(hook(which, f"residual/{i+1}")))
    try:
        for batch in loader:
            selection = torch.randperm(batch.num_nodes, generator=rng)[:atoms_per_batch]
            for model in models:
                model(batch.clone().to(device))
    finally:
        for handle in handles:
            handle.remove()
        for model in models:
            model.cpu()
    return [{name: torch.cat(values) for name, values in source.items()} for source in features]


def graph_maps(features, group, mode, device):
    """Cluster full-graph nodes; residual additions share one common field map."""
    if mode == "concatenation":
        e = identity_element(group)
        return {
            name: {
                "source_fields": value.shape[-1],
                "clusters": [{i: e} for i in range(2 * value.shape[-1])],
            }
            for name, value in features[0].items()
        }, {"compression": False}
    tables = {
        name: correlations(value, features[1][name], group, device, combined=True)
        for name, value in features[0].items()
        if not name.startswith(("norm1/", "norm2/"))
    }
    residual_names = [name for name in tables if name.startswith(("residual/", "middle/"))]
    residual = np.mean([tables[name] for name in residual_names], axis=0)
    specs, diagnostics = {}, {}
    for name, value in features[0].items():
        if name.startswith(("norm1/", "norm2/")):
            e = identity_element(group)
            specs[name] = {
                "source_fields": value.shape[-1],
                "clusters": [{i: e} for i in range(2 * value.shape[-1])],
            }
            continue
        table = tables[name]
        if name in residual_names:
            if "residual/0" in specs:
                specs[name] = specs["residual/0"]
                continue
            table = residual
        selected = table.copy()
        if mode == "phaseblind":
            selected[:] = -np.inf
            selected[identity_element(group)] = table[identity_element(group)]
        elif mode != "groupaware":
            raise ValueError(mode)
        clusters, info = zip_clusters(selected, group, alpha=0.3, beta=1.0)
        specs[name] = {
            "source_fields": features[0][name].shape[-1],
            "clusters": [{int(s): int(q) for s, q in cluster.items()} for cluster in clusters],
        }
        diagnostics[name] = info
    diagnostics["residual_constraint"] = (
        "One shared residual map across embedding, attention additions, and FFN additions; M U = I preserves identity skips"
    )
    diagnostics["normalization_policy"] = (
        "Retain both normalized source streams without extra projection loss; downstream affine maps absorb their concatenation exactly"
    )
    return specs, diagnostics


def single_pair_candidates(left, right, group, device, top_k=3):
    """Predeclared one-pair choices, ranked only on training activations."""
    table = correlations(left, right, group, device, combined=True)
    width = left.shape[-1]
    values = torch.cat((left, right), -1).double()
    means = values.mean((0, 1)).numpy()
    energy = values.square().mean((0, 1)).numpy()
    std = values.var((0, 1), unbiased=False).sqrt().numpy()
    phases = table.argmax(0)
    scores = table.max(0)
    difference = np.maximum(
        energy[:, None]
        + energy[None, :]
        - 2 * (scores * std[:, None] * std[None, :] + means[:, None] * means[None, :]),
        0,
    )
    # Equal weight to the relative reconstruction MSE of the two selected fields.
    relative_mse = (
        difference
        / 8
        * (1 / np.maximum(energy[:, None], 1e-30) + 1 / np.maximum(energy[None, :], 1e-30))
    )
    cross = [(s, t) for s in range(width) for t in range(width, 2 * width)]
    selected = {}

    def add(label, pair):
        selected.setdefault(pair, []).append(label)

    ranked = sorted(cross, key=lambda pair: -scores[pair])
    for rank, pair in enumerate(ranked[:top_k], 1):
        add(f"cross_correlation_rank{rank}", pair)
    add("cross_min_relative_reconstruction", min(cross, key=lambda pair: relative_mse[pair]))
    for origin in (0, 1):
        pairs = [
            (s, t)
            for s in range(origin * width, (origin + 1) * width)
            for t in range(s + 1, (origin + 1) * width)
        ]
        if pairs:
            add(f"within_source{origin}_max_correlation", max(pairs, key=lambda pair: scores[pair]))
    candidates = []
    for (s, t), labels in selected.items():
        q = int(phases[s, t])
        x = values[..., s]
        y = values[:, group.cayley_table[:, q], t]
        mse = float((x - y).square().mean())
        candidates.append(
            {
                "labels": labels,
                "members": [s, t],
                "phase": q,
                "correlation": float(scores[s, t]),
                "origins": [s // width, t // width],
                "fields": [s % width, t % width],
                "means": [float(means[s]), float(means[t])],
                "standard_deviations": [float(std[s]), float(std[t])],
                "std_ratio_second_over_first": float(std[t] / max(std[s], 1e-30)),
                "mean_gap_over_pooled_std": float(
                    abs(means[s] - means[t]) / max(np.sqrt((std[s] ** 2 + std[t] ** 2) / 2), 1e-30)
                ),
                "selected_field_relative_rms_errors": [
                    float(np.sqrt(mse / (4 * max(energy[i], 1e-30)))) for i in (s, t)
                ],
                "mean_selected_field_relative_mse": float(relative_mse[s, t]),
            }
        )
    return candidates


def single_pair_spec(width, group, members, phase):
    """Exactly one size-two cluster, all other fields retained as singletons."""
    s, t = members
    if not 0 <= s < t < 2 * width:
        raise ValueError("Expected two ordered distinct fields")
    e = identity_element(group)
    return {
        "source_fields": width,
        "clusters": [{s: e, t: int(phase)}] + [{i: e} for i in range(2 * width) if i not in (s, t)],
    }


def oracle_graph_maps(features, group, plans=None):
    """Known inverse correspondence for a duplicate or exactly transported copy."""
    specs, _ = graph_maps(features, group, "concatenation", "cpu")
    e = identity_element(group)
    for name, spec in specs.items():
        if name.startswith(("norm1/", "norm2/")):
            continue
        width = spec["source_fields"]
        if plans is None:
            permutation, phases = torch.arange(width), torch.full((width,), e)
        else:
            permutation, phases = (
                plans["hidden"][int(name.split("/")[1])]
                if name.startswith("hidden/")
                else plans["residual"]
            )
        inverse_permutation = permutation.argsort()
        spec["clusters"] = [
            {
                i: e,
                width
                + int(inverse_permutation[i]): int(
                    group.inverse_indices[phases[inverse_permutation[i]]]
                ),
            }
            for i in range(width)
        ]
    return specs


def assign(scores):
    rows, cols = linear_sum_assignment(scores, maximize=True)
    permutation = np.empty(len(rows), dtype=np.int64)
    permutation[rows] = cols
    return permutation


def identity_element(group):
    return int(torch.linalg.matrix_norm(group.elements - torch.eye(3), dim=(-2, -1)).argmin())


def hidden_identity(model):
    return [identity(layer.linear1.out_channels) for layer in model.net.layers] + [
        identity(model.net.scalar_readout[0].out_channels)
    ]


@torch.inference_mode()
def collect(models, loader, atoms_per_batch, seed, device):
    """Capture identical atom/group observations in both models, before any matching."""
    features = [{}, {}]
    handles = []
    indices = {}
    counters = [{}, {}]
    rng = torch.Generator().manual_seed(seed)
    group_order = models[0].net.group.G

    def capture(which, name, tensor):
        if tensor.ndim == 2:
            tensor = tensor.unflatten(-1, (group_order, tensor.shape[-1] // group_order))
        else:
            tensor = tensor.reshape(tensor.shape[0], group_order, -1)
        count = tensor.shape[0]
        if count not in indices:
            indices[count] = torch.randperm(count, generator=rng)[:atoms_per_batch]
        samples = tensor[indices[count].to(tensor.device)].detach().float().cpu()
        features[which].setdefault(name, []).append(samples)

    def pre(which, name):
        def hook(_module, inputs):
            capture(which, name, inputs[0])

        return hook

    def rotary(which, index):
        def hook(_module, _inputs, kwargs, output):
            if kwargs.get("inverse", False):
                return
            call = counters[which].get(index, 0)
            counters[which][index] = call + 1
            capture(which, f'attention/{index}/{("q", "k", "v")[call]}', output)

        return hook

    for which, model in enumerate(models):
        model.to(device).eval()
        for index, layer in enumerate(model.net.layers):
            for name in ("norm1", "norm2"):
                handles.append(
                    getattr(layer, name).register_forward_pre_hook(
                        pre(which, f"residual/{index}/{name}")
                    )
                )
            handles.append(layer.linear2.register_forward_pre_hook(pre(which, f"hidden/{index}")))
            handles.append(
                layer.interaction.rope_emb.register_forward_hook(
                    rotary(which, index), with_kwargs=True
                )
            )
        handles.append(
            model.net.scalar_readout[2].register_forward_pre_hook(pre(which, "hidden/readout"))
        )
    try:
        for batch in loader:
            indices.clear()
            for which, model in enumerate(models):
                counters[which].clear()
                model(batch.to(device))
    finally:
        for handle in handles:
            handle.remove()
        for model in models:
            model.cpu()
    return [{key: torch.cat(value) for key, value in source.items()} for source in features]


@torch.inference_mode()
def correlations(left, right, group, device, combined=False):
    """c[q,i,j] = Corr(left[:,g,i], right[:,g*q,j]); q is a direct index multiplier."""
    x = torch.cat((left, right), dim=-1) if combined else left
    y = x if combined else right
    x, y = x.to(device), y.to(device)
    x = x - x.mean((0, 1), keepdim=True)
    y = y - y.mean((0, 1), keepdim=True)
    x = x / x.square().sum((0, 1), keepdim=True).sqrt().clamp_min(1e-12)
    y = y / y.square().sum((0, 1), keepdim=True).sqrt().clamp_min(1e-12)
    table = group.cayley_table.to(device)
    return (
        torch.stack(
            [x.flatten(0, 1).T @ y[:, table[:, q], :].flatten(0, 1) for q in range(group.G)]
        )
        .cpu()
        .numpy()
    )


def field_assignment(corr, allowed):
    scores = corr[allowed]
    best = scores.argmax(0)
    permutation = assign(scores.max(0))
    phases = np.asarray(allowed)[best[np.arange(len(permutation)), permutation]]
    return (torch.from_numpy(permutation), torch.from_numpy(phases)), {
        "mean_correlation": float(scores.max(0)[np.arange(len(permutation)), permutation].mean()),
        "nonidentity_fraction": float(np.mean(phases != 0)),
        "permutation": permutation.tolist(),
        "frame_shifts": phases.tolist(),
    }


def residual_assignment(tables, allowed, group):
    corr = np.mean(tables, axis=0)
    channels = corr.shape[-1]
    half = channels // 2
    best = None
    for q in allowed:
        scores = (corr[q, :half, :half] + corr[q, half:, half:]) / 2
        permutation = assign(scores)
        score = float(scores[np.arange(half), permutation].mean())
        if best is None or score > best[0]:
            best = score, q, permutation
    score, q, permutation = best
    plan = torch.from_numpy(np.concatenate((permutation, permutation + half))), torch.full(
        (channels,), q
    )
    return plan, {
        "mean_correlation": score,
        "group_element": q,
        "frequency_permutation": permutation.tolist(),
    }


def attention_assignment(corr, attention, allowed):
    heads, dim = attention.effective_num_heads, attention.head_dim
    pairs = dim // 2
    choices = {}
    head_scores = np.empty((heads, heads))
    for target in range(heads):
        for source in range(heads):
            best = None
            for q in allowed:
                block = corr[
                    q, target * dim : (target + 1) * dim, source * dim : (source + 1) * dim
                ]
                straight = (block[0::2, 0::2] + block[1::2, 1::2]) / 2
                swapped = (block[0::2, 1::2] + block[1::2, 0::2]) / 2
                scores = np.maximum(straight, swapped)
                permutation = assign(scores)
                score = float(scores[np.arange(pairs), permutation].mean())
                swaps = (swapped > straight)[np.arange(pairs), permutation].astype(np.int64)
                if best is None or score > best[0]:
                    best = score, q, permutation, swaps
            head_scores[target, source] = best[0]
            choices[target, source] = best
    permutation = assign(head_scores)
    selected = [choices[target, source] for target, source in enumerate(permutation)]
    plan = (
        torch.from_numpy(permutation),
        torch.tensor([x[1] for x in selected]),
        torch.from_numpy(np.stack([x[2] for x in selected])),
        torch.from_numpy(np.stack([x[3] for x in selected])),
    )
    return plan, {
        "mean_correlation": float(head_scores[np.arange(heads), permutation].mean()),
        "head_permutation": permutation.tolist(),
        "frame_shifts": plan[1].tolist(),
        "pair_permutations": plan[2].tolist(),
        "pair_swaps": plan[3].tolist(),
    }


@torch.no_grad()
def average(left, right):
    result = copy.deepcopy(left)
    parameters = dict(right.named_parameters())
    for name, parameter in result.named_parameters():
        parameter.copy_((parameter + parameters[name]) / 2)
    return result


def zip_clusters(corr, group, alpha=0.3, beta=0.125, target_widths=None, first_pair=None):
    """Complete-link greedy ZipIt; optionally retain a nested 2C->C path."""
    total = corr.shape[1]
    width = total // 2
    table = group.cayley_table.numpy()
    inverse = group.inverse_indices.numpy()
    identity_q = identity_element(group)
    clusters = [{index: identity_q} for index in range(total)]
    penalties = [1.0] * total
    budget = int((width // 2) * beta)
    used = [0, 0]
    selected_scores = []
    nonidentity = 0
    requested = {width} if target_widths is None else set(target_widths)
    if not requested or any(not isinstance(n, int) or not width <= n <= total for n in requested):
        raise ValueError("Target field widths must lie between C and 2C")
    if first_pair is not None:
        s, t = first_pair["members"]
        if not 0 <= s < width <= t < total or not 0 <= first_pair["phase"] < group.G:
            raise ValueError("The initial pair must be cross-source with a valid phase")
    snapshots = {}

    def diagnostics():
        return {
            "alpha": alpha,
            "beta": beta,
            "within_model_merges": used.copy(),
            "cluster_sizes": [len(c) for c in clusters],
            "nonidentity_group_merges": nonidentity,
            "mean_selected_correlation": (
                float(np.mean(selected_scores)) if selected_scores else None
            ),
        }

    def snapshot():
        if len(clusters) in requested:
            snapshots[len(clusters)] = {"clusters": [c.copy() for c in clusters], **diagnostics()}

    snapshot()
    for step in range(total - min(requested)):
        best = None
        for i, left in enumerate(clusters):
            left_origins = {s // width for s in left}
            for j in range(i + 1, len(clusters)):
                right = clusters[j]
                origins = {s // width for s in right}
                same = len(origins) == len(left_origins) == 1 and origins == left_origins
                if same and used[next(iter(origins))] >= budget:
                    continue
                values = np.full(group.G, np.inf)
                for s, ps in left.items():
                    for t, pt in right.items():
                        # Corr(F_s(g*ps), F_t(g*q*pt)) after substituting h=g*ps.
                        relative = table[table[inverse[ps], np.arange(group.G)], pt]
                        values = np.minimum(values, corr[relative, s, t])
                q = int(values.argmax())
                raw = float(values[q])
                ranked = raw * penalties[i] * penalties[j]
                if best is None or ranked > best[0]:
                    best = ranked, raw, q, i, j, same
        if step == 0 and first_pair is not None:
            i, j = first_pair["members"]
            q = int(first_pair["phase"])
            raw = float(corr[q, i, j])
            best = raw, raw, q, i, j, False
        if best is None:
            raise RuntimeError("No admissible ZipIt merge")
        _, raw, q, i, j, same = best
        if same:
            used[next(iter({s // width for s in clusters[i]}))] += 1
        clusters[i].update({s: int(table[q, ps]) for s, ps in clusters[j].items()})
        penalties[i] *= penalties[j] * alpha
        clusters.pop(j)
        penalties.pop(j)
        selected_scores.append(raw)
        nonidentity += int(q != identity_q)
        snapshot()
    info = diagnostics()
    if target_widths is not None:
        info["snapshots"] = snapshots
        info["first_pair"] = first_pair
    return clusters, info


@torch.no_grad()
def zip_feedforward(result_first, result_second, first, second, clusters, group):
    """Absorb aligned averaging into W1 and source-wise copying into W2."""
    table, inverse = group.cayley_table, group.inverse_indices
    group_indices = torch.arange(group.G)
    width = first[0].out_channels
    result_first.kernel.zero_()
    result_first.bias.zero_()
    result_second.kernel.zero_()
    result_second.bias.copy_((first[1].bias + second[1].bias) / 2)
    for output, members in enumerate(clusters):
        for source, phase in members.items():
            origin, field = divmod(source, width)
            layer1, layer2 = (first, second)[origin]
            result_first.kernel[:, output, :].add_(
                layer1.kernel[table[group_indices, phase], field, :] / len(members)
            )
            result_first.bias[output].add_(layer1.bias[field] / len(members))
            result_second.kernel[:, :, output].add_(
                layer2.kernel[table[inverse[phase], group_indices], :, field] / 2
            )


def matching_tables(a, b, calibration, device):
    features = collect([a, b], calibration, 64, 20261021, device)
    group = a.net.group
    residual = [
        correlations(features[0][key], features[1][key], group, device)
        for key in features[0]
        if key.startswith("residual/")
    ]
    attention, hidden = [], []
    for index in range(len(a.net.layers)):
        attention.append(
            np.mean(
                [
                    correlations(
                        features[0][f"attention/{index}/{kind}"],
                        features[1][f"attention/{index}/{kind}"],
                        group,
                        device,
                    )
                    for kind in ("q", "k", "v")
                ],
                axis=0,
            )
        )
        hidden.append(
            correlations(
                features[0][f"hidden/{index}"],
                features[1][f"hidden/{index}"],
                group,
                device,
                combined=True,
            )
        )
    return residual, attention, hidden


def construct(a, b, tables, method, device, probe):
    if method == "direct_average":
        return (
            b,
            average(a, b),
            {"construction": "Unaligned parameter average; task heads retained separately"},
        )
    residual_tables, attention_tables, hidden_tables = tables
    group = a.net.group
    allowed = [identity_element(group)] if method == "phaseblind_zipit" else list(range(group.G))
    residual, residual_meta = residual_assignment(residual_tables, allowed, group)
    attention, attention_meta = zip(
        *[
            attention_assignment(table, layer.interaction, allowed)
            for table, layer in zip(attention_tables, a.net.layers)
        ]
    )
    hidden = hidden_identity(b)
    metadata = {"residual": residual_meta, "attention": list(attention_meta)}
    if method == "groupaware_matched_average":
        matches = [
            field_assignment(
                table[:, : layer.linear1.out_channels, layer.linear1.out_channels :], allowed
            )
            for table, layer in zip(hidden_tables, a.net.layers)
        ]
        hidden[:-1] = [match[0] for match in matches]
        metadata["hidden_matching"] = [match[1] for match in matches]
    aligned = copy.deepcopy(b)
    transport_model(aligned, residual, hidden, list(attention))
    before, _ = predict(b, [probe], device, specialist=True)
    after, _ = predict(aligned, [probe], device, specialist=True)
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-6)
    metadata["exact_alignment_probe_max_error"] = float((after - before).abs().max())
    common = average(a, aligned)
    if method.endswith("_zipit"):
        metadata["ffn_clusters"] = []
        for index, table in enumerate(hidden_tables):
            selected = table.copy()
            if method == "phaseblind_zipit":
                selected[:] = -np.inf
                selected[identity_element(group)] = table[identity_element(group)]
            clusters, info = zip_clusters(selected, group, alpha=0.3, beta=1.0)
            dst = common.net.layers[index]
            left, right = a.net.layers[index], aligned.net.layers[index]
            zip_feedforward(
                dst.linear1,
                dst.linear2,
                (left.linear1, left.linear2),
                (right.linear1, right.linear2),
                clusters,
                group,
            )
            info["members"] = [
                {str(source): int(phase) for source, phase in cluster.items()}
                for cluster in clusters
            ]
            metadata["ffn_clusters"].append(info)
    return aligned, common, metadata


def aligned_source(source, metadata):
    """Restore the recorded residual/attention gauge; hidden gauges can stay identity."""
    if metadata is None:
        return copy.deepcopy(source)
    result = copy.deepcopy(source)
    info = metadata["residual"]
    half = result.net.hidden_dim // result.net.group.G // 2
    permutation = torch.tensor(info["frequency_permutation"])
    residual = (
        torch.cat((permutation, permutation + half)),
        torch.full((2 * half,), info["group_element"], dtype=torch.long),
    )
    attention = [
        (
            torch.tensor(x["head_permutation"]),
            torch.tensor(x["frame_shifts"]),
            torch.tensor(x["pair_permutations"]),
            torch.tensor(x["pair_swaps"]),
        )
        for x in metadata["attention"]
    ]
    transport_model(result, residual, hidden_identity(result), attention)
    return result

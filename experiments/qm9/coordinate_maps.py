"""Exact group-compatible coordinate transports for the QM9 pilot."""

import torch
from torch import nn


def identity(channels):
    return torch.arange(channels), torch.zeros(channels, dtype=torch.long)


def random_fields(channels, group_order, rng):
    return torch.randperm(channels, generator=rng), torch.randint(
        group_order, (channels,), generator=rng
    )


def apply_map(x, plan, group):
    permutation, phase = plan
    x = x.unflatten(-1, (group.G, len(permutation)))
    indices = group.cayley_table[torch.arange(group.G)[:, None], phase[None, :]]
    return x[..., indices, permutation[None, :]].flatten(-2)


@torch.no_grad()
def transport_linear(layer, input_plan, output_plan):
    """K'[r,o,i] = K[q_i^-1 r q_o, pi_o(o), pi_i(i)]."""
    pin, qin = input_plan
    pout, qout = output_plan
    table, inverse = layer.cayley_table, layer.inverse_indices
    r = torch.arange(layer.G)[:, None, None]
    indices = table[table[inverse[qin][None, None, :], r], qout[None, :, None]]
    layer.kernel.copy_(layer.kernel.clone()[indices, pout[None, :, None], pin[None, None, :]])
    if layer.bias is not None:
        layer.bias.copy_(layer.bias.clone()[pout])


@torch.no_grad()
def transport_model(model, residual, hidden, attention_plans):
    """Apply explicit plans in-place on CPU; preserve the scalar source function.

    attention_plans: per-layer (head permutation, frame shifts, pair permutation,
    pair swaps). hidden: one plan per FFN plus scalar-readout hidden layer.
    """
    net = model.net
    group = net.group
    permutation, phases = residual
    if not torch.all(phases == phases[0]):
        raise ValueError("Residual LayerNorm requires one shared frame shift")
    channels = net.hidden_dim // group.G
    half = channels // 2
    pairs = permutation[:half]
    if not torch.equal(permutation[half:], pairs + half):
        raise ValueError("APE requires coupled cosine/sine permutations")
    transport_linear(net.x_embedder, identity(net.x_embedder.in_channels), residual)
    net.ape.freqs.copy_(
        group.elements[phases[0]].type_as(net.ape.freqs) @ net.ape.freqs.clone()[:, pairs]
    )
    for index, block in enumerate(net.layers):
        for norm in (block.norm1, block.norm2):
            norm.weight.copy_(norm.weight.clone()[permutation])
            norm.bias.copy_(norm.bias.clone()[permutation])
        transport_linear(block.linear1, residual, hidden[index])
        transport_linear(block.linear2, hidden[index], residual)
        attention = block.interaction
        if attention.k_proj is not None or attention.rope_emb_v is not None:
            raise ValueError("This adapter requires fixed keys and shared Q/K/V RoPE")
        if not isinstance(attention.q_norm, torch.nn.Identity):
            raise ValueError("Q/K normalization is not covered by this adapter")
        head_perm, head_phases, pair_perm, swaps = attention_plans[index]
        dim = attention.head_dim
        permutation_t = (
            head_perm[:, None, None] * dim
            + 2 * pair_perm[:, :, None]
            + (torch.arange(2)[None, None, :] ^ swaps[:, :, None])
        ).flatten()
        internal = permutation_t, head_phases.repeat_interleave(dim)
        for projection in (attention.q_proj, attention.v_proj):
            transport_linear(projection, residual, internal)
        transport_linear(attention.out_proj, internal, residual)
        freqs = attention.rope_emb.freqs.clone()[head_perm[:, None], pair_perm]
        freqs = torch.einsum("hij,hfj->hfi", group.elements[head_phases].type_as(freqs), freqs)
        attention.rope_emb.freqs.copy_(freqs * (1 - 2 * swaps)[..., None])
    transport_linear(net.scalar_readout[0], residual, hidden[-1])
    transport_linear(net.scalar_readout[2], hidden[-1], identity(net.output_dim))


@torch.no_grad()
def random_model_coordinates(model, rng):
    """Apply a reproducible exact pilot-model gauge and return its known plans."""
    group = model.net.group
    channels = model.net.hidden_dim // group.G
    pairs = torch.randperm(channels // 2, generator=rng)
    residual = (
        torch.cat((pairs, pairs + channels // 2)),
        torch.full((channels,), int(torch.randint(1, group.G, (), generator=rng))),
    )
    hidden = [random_fields(layer.linear1.out_channels, group.G, rng) for layer in model.net.layers]
    hidden.append(random_fields(model.net.scalar_readout[0].out_channels, group.G, rng))
    attention = []
    for layer in model.net.layers:
        heads, dim = layer.interaction.effective_num_heads, layer.interaction.head_dim
        attention.append(
            (
                torch.randperm(heads, generator=rng),
                torch.randint(1, group.G, (heads,), generator=rng),
                torch.stack([torch.randperm(dim // 2, generator=rng) for _ in range(heads)]),
                torch.randint(2, (heads, dim // 2), generator=rng),
            )
        )
    transport_model(model, residual, hidden, attention)
    return {"residual": residual, "hidden": hidden, "attention": attention}


class FieldMap(nn.Module):
    """Regular-field M (align/average) and U (copy/undo), with M U = I."""

    def __init__(self, group, source_fields, clusters):
        super().__init__()
        self.G, self.source_fields, self.output_fields = group.G, source_fields, len(clusters)
        self.clusters = [{int(s): int(q) for s, q in cluster.items()} for cluster in clusters]
        if not self.clusters or any(not cluster for cluster in self.clusters):
            raise ValueError("Every merged field must have at least one source member")
        if sorted(s for cluster in self.clusters for s in cluster) != list(
            range(2 * source_fields)
        ):
            raise ValueError("Clusters must partition both source field sets")
        assignment = torch.empty(2 * source_fields, dtype=torch.long)
        phases = torch.empty_like(assignment)
        weights = torch.empty(2 * source_fields)
        for output, cluster in enumerate(self.clusters):
            for source, phase in cluster.items():
                assignment[source], phases[source] = output, phase
                weights[source] = 1 / len(cluster)
        self.register_buffer("assignment", assignment)
        self.register_buffer("phases", phases)
        self.register_buffer("weights", weights)
        self.register_buffer("merge_indices", group.cayley_table[:, phases].clone())
        self.register_buffer(
            "unmerge_indices", group.cayley_table[:, group.inverse_indices[phases]].clone()
        )
        self.register_buffer("source_indices", torch.arange(2 * source_fields))

    def merge(self, left, right):
        values = torch.cat(
            [x.unflatten(-1, (self.G, self.source_fields)) for x in (left, right)], -1
        )
        aligned = values[..., self.merge_indices, self.source_indices] * self.weights
        output = aligned.new_zeros(*aligned.shape[:-1], self.output_fields)
        output.scatter_add_(-1, self.assignment.expand_as(aligned), aligned)
        return output.flatten(-2)

    def project(self, left, right):
        return self.unmerge(self.merge(left, right))

    def unmerge(self, value):
        value = value.unflatten(-1, (self.G, self.output_fields))
        copied = value[..., self.unmerge_indices, self.assignment]
        return [part.flatten(-2) for part in copied.split(self.source_fields, dim=-1)]


class AffineFieldProjection(FieldMap):
    """Fixed, field-wise T^-1 U M T; means/scales are invariant over group axes.

    This is an affine diagnostic extension, not the original linear zip maps.
    Only fields participating in non-singleton clusters are normalized.
    """

    def __init__(self, group, source_fields, clusters, means, scales, mode):
        super().__init__(group, source_fields, clusters)
        if mode not in ("raw", "mean", "scale", "both", "roundtrip"):
            raise ValueError(mode)
        self.mode = mode
        affected = [s for c in self.clusters if len(c) > 1 for s in c]
        center, gain = torch.zeros(2 * source_fields), torch.ones(2 * source_fields)
        if mode in ("mean", "both", "roundtrip"):
            center[affected] = torch.as_tensor(means, dtype=torch.float32)[affected]
        if mode in ("scale", "both", "roundtrip"):
            gain[affected] = torch.as_tensor(scales, dtype=torch.float32)[affected].clamp_min(1e-6)
        self.register_buffer("center", center.reshape(2, 1, 1, source_fields))
        self.register_buffer("gain", gain.reshape(2, 1, 1, source_fields))

    def project(self, left, right):
        values = [v.unflatten(-1, (self.G, self.source_fields)) for v in (left, right)]
        normalized = [(v - self.center[i]) / self.gain[i] for i, v in enumerate(values)]
        if self.mode != "roundtrip":
            normalized = [
                v.unflatten(-1, (self.G, self.source_fields))
                for v in super().project(*(v.flatten(-2) for v in normalized))
            ]
        return [(v * self.gain[i] + self.center[i]).flatten(-2) for i, v in enumerate(normalized)]


@torch.no_grad()
def absorb_linear(left, right, input_map, output_map, solid, initialize=True):
    """Exactly absorb M_out diag(W_A,W_B) U_in into a native group convolution."""
    from platonic_transformers.models.platoformer.linear import PlatonicLinear

    if left.in_channels != input_map.source_fields or left.out_channels != output_map.source_fields:
        raise ValueError("Source projection and map dimensions disagree")
    if (left.bias is None) != (right.bias is None):
        raise ValueError("Source bias conventions differ")
    result = PlatonicLinear(
        input_map.G * input_map.output_fields,
        output_map.G * output_map.output_fields,
        solid,
        bias=left.bias is not None,
    )
    if not initialize:
        return result
    result.kernel.zero_()
    if result.bias is not None:
        result.bias.zero_()
    table, inverse = left.cayley_table, left.inverse_indices
    r = torch.arange(left.G)
    for output, members in enumerate(output_map.clusters):
        for source, qout in members.items():
            origin, field = divmod(source, left.out_channels)
            layer = (left, right)[origin]
            for i in range(left.in_channels):
                source_input = origin * left.in_channels + i
                target_input = int(input_map.assignment[source_input])
                qin = int(input_map.phases[source_input])
                indices = table[table[inverse[qin], r], qout]
                result.kernel[:, output, target_input].add_(
                    layer.kernel[indices, field, i] / len(members)
                )
            if result.bias is not None:
                result.bias[output].add_(layer.bias[field] / len(members))
    return result

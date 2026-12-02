"""Streaming calibration and dense 3D transport for regular and scalar matching."""
import copy

import torch
from torch import nn

from common.reconstruction import fit_decoder, reconstruction_error
from common.zipit_reference import official
from training.volumetric.cube import GROUP, channel_indices
from training.volumetric.model import FieldNorm
from experiments.planar.regular_ward import match_partition
from merging.planar.zipit import ZipMap

METHODS = ('scalar', 'scalar_fit', 'regular', 'regular_fit')


def interfaces(source, depth):
    if not 1 <= depth <= len(source.blocks):
        raise ValueError('Shared depth must end at an existing residual block')
    endpoint = {}
    for i, stage in enumerate(source.block_stages[:depth]):
        endpoint[stage] = f'block.{i}'
    return list(endpoint.values()) + [f'branch.{i}' for i in range(depth)]


@torch.inference_mode()
def moments(sources, loader, device, spatial_samples, seed, depth=None, *, sample_depth=None):
    keys = interfaces(sources[0], depth or len(sources[0].blocks))
    draw_keys = interfaces(sources[0], sample_depth) if sample_depth is not None else keys
    if not set(keys).issubset(draw_keys):
        raise ValueError('Sampling schedule must include all requested interfaces')
    generator = torch.Generator().manual_seed(seed)
    records = {}
    for images, _ in loader:
        paired = []
        for source in sources:
            trace = {}
            source(images.to(device), trace)
            paired.append(trace)
        for key in draw_keys:
            count = paired[0][key].shape[2:].numel()
            # Preserve the frozen full-depth draws when only the shared prefix needs maps.
            sample = torch.randperm(count, generator=generator)[:spatial_samples]
            if key not in keys:
                continue
            sample = sample.to(device)
            features = [trace[key].flatten(2) for trace in paired]
            joint = torch.cat([x.index_select(2, sample) for x in features], 1)
            joint = joint.transpose(1, 2).reshape(-1, joint.shape[1]).double().cpu()
            if key not in records:
                width = joint.shape[1]
                records[key] = dict(sum=torch.zeros(width, dtype=torch.double),
                                    product=torch.zeros(width, width, dtype=torch.double), count=0)
            record = records[key]
            record['sum'] += joint.sum(0)
            record['product'] += joint.T @ joint
            record['count'] += len(joint)
    return records


def pearson(record):
    total, product, n = record['sum'], record['product'], record['count']
    if n < 2:
        raise ValueError('Pearson needs at least two spatial observations')
    cov = (product - torch.outer(total, total) / n) / (n - 1)
    sd = cov.diag().clamp_min(0).sqrt()
    return (cov / torch.outer(sd, sd).clamp_min(1e-7)).clamp(-1, 1)


def invariant_moment(raw, group=GROUP):
    symmetric = torch.zeros_like(raw)
    for g in range(group.order):
        indices = channel_indices(len(raw), g, group=group)
        symmetric += raw[indices[:, None], indices]
    symmetric /= group.order
    for g in range(group.order):
        indices = channel_indices(len(raw), g, group=group)
        torch.testing.assert_close(symmetric, symmetric[indices[:, None], indices], rtol=1e-12, atol=1e-12)
    return symmetric


def audit_maps(merge, unmerge, structured, group=GROUP):
    if not structured:
        return {}
    identity = torch.eye(len(merge), dtype=merge.dtype)
    torch.testing.assert_close(merge @ unmerge, identity, atol=2e-7, rtol=2e-7)
    merge_error, unmerge_error = 0., 0.
    for g in range(group.order):
        src, dst = channel_indices(len(unmerge), g, group=group), channel_indices(len(merge), g, group=group)
        merge_error = max(merge_error, float((merge[dst[:, None], src] - merge).abs().max()))
        unmerge_error = max(unmerge_error, float((unmerge[src[:, None], dst] - unmerge).abs().max()))
    if max(merge_error, unmerge_error) > 2e-7:
        raise AssertionError('Map fails canonical cube-group intertwining')
    return dict(merge_max_error=merge_error, unmerge_max_error=unmerge_error)


def make_maps(records, width_ratio, ridge, group=GROUP):
    order = group.order

    matcher, provenance = official()
    variants = {method: {} for method in METHODS}
    for key, record in records.items():
        corr = pearson(record)
        width = len(corr) // 2
        target = max(1, round(width / order * width_ratio)) * order
        if not 0 < target < len(corr):
            raise ValueError('Width ratio must leave a compressed, positive regular width')
        if int(len(corr) / target + .5) != 2:
            raise ValueError('Pinned ZipIt infers source count from width; choose a width preserving two inferred sources')
        raw = record['product'] / record['count']
        moment = invariant_moment(raw, group)
        regular = match_partition(corr, target, group=group)
        m, u = matcher['match_tensors_zipit'](
            {'cossim': corr.float().clone()}, r=1 - target / len(corr), a=.3, b=1.)
        if len(m) != target:
            raise AssertionError(f'Pinned ZipIt target {target} returned {len(m)}')
        for name, anchor in (('scalar', ZipMap(m, u, {})), ('regular', regular)):
            structured = name == 'regular'
            am, au = anchor.merge.double(), anchor.unmerge.double()
            anchor.metadata.update(target_channels=target, samples=record['count'],
                                   raw_reconstruction_error=reconstruction_error(raw, am, au),
                                   **audit_maps(am, au, structured, group))
            fm, fu, diagnostics = fit_decoder(moment, au, ridge=ridge)
            fitted = ZipMap(fm.float(), fu.float(), dict(
                **diagnostics, **audit_maps(fm, fu, structured, group), target_channels=target,
                samples=record['count'], raw_reconstruction_error=reconstruction_error(raw, fm, fu)))
            variants[name][key] = anchor
            variants[f'{name}_fit'][key] = fitted
    return variants, provenance


@torch.no_grad()
def transport_conv(sources, merge, unmerge):
    """Contract channel indices of expanded Conv3d kernels at every offset."""
    ref = sources[0]
    signature = (ref.kernel_size, ref.padding, ref.stride, ref.dilation, ref.groups, ref.padding_mode)
    if (ref.groups != 1 or ref.padding_mode != 'zeros'
            or any((c.kernel_size, c.padding, c.stride, c.dilation, c.groups, c.padding_mode) != signature
                   for c in sources)):
        raise ValueError('Expected compatible, dense Conv3d source operators with zero padding')
    merge, unmerge = merge.to(ref.weight), unmerge.to(ref.weight)
    outputs = merge.split([c.out_channels for c in sources], dim=1)
    inputs = unmerge.split([c.in_channels for c in sources], dim=0)
    weights = sum(torch.einsum('ao,oixyz,ib->abxyz', m, conv.weight, u)
                  for m, conv, u in zip(outputs, sources, inputs))
    has_bias = any(c.bias is not None for c in sources)
    result = nn.Conv3d(weights.shape[1], weights.shape[0], ref.kernel_size, stride=ref.stride,
                       padding=ref.padding, dilation=ref.dilation, bias=has_bias,
                       device=weights.device, dtype=weights.dtype)
    result.weight.copy_(weights)
    if has_bias:
        result.bias.copy_(sum(m @ conv.bias for m, conv in zip(outputs, sources) if conv.bias is not None))
    return result


@torch.no_grad()
def transport_norm(sources, merge, structured):
    """Initialize affine values with the anchor, then estimate entirely new BN moments."""
    ref = sources[0]
    channels, order = len(merge), ref.order
    norm = (FieldNorm(channels // order, order=order, eps=ref.eps) if structured
            else nn.BatchNorm3d(channels, eps=ref.eps)).to(ref.weight)
    for name in ('weight', 'bias'):
        values = torch.cat([getattr(bn, name).repeat_interleave(order) for bn in sources])
        result = merge.to(values) @ values
        if structured:
            result = result.reshape(-1, order).mean(1)
        getattr(norm, name).copy_(result)
    return norm


class ChannelMap(nn.Conv3d):
    def __init__(self, matrix):
        super().__init__(matrix.shape[1], matrix.shape[0], 1, bias=False, device=matrix.device, dtype=matrix.dtype)
        with torch.no_grad():
            self.weight.copy_(matrix[:, :, None, None, None])


class Suffix(nn.Module):
    def __init__(self, source, depth, decoder):
        super().__init__()
        self.decode = ChannelMap(decoder.to(source.head.weight))
        self.blocks = copy.deepcopy(source.blocks[depth:])
        self.head = copy.deepcopy(source.head)
        self.fields = source.fields[-1]
        self.order = source.order

    def forward(self, x, trace=None):
        x = self.decode(x)
        if trace is not None:
            trace['decoded'] = x
        for index, block in enumerate(self.blocks):
            x = block(x, trace, index)
            if trace is not None:
                trace[f'block.{index}'] = x
        return self.head(x.reshape(len(x), self.fields, self.order, -1).mean((2, 3)))


class Merged(nn.Module):
    def __init__(self, sources, maps, anchors, depth, structured):
        super().__init__()
        source = sources[0]
        count = len(source.blocks)
        keys = interfaces(source, depth)
        streams = [key for key in keys if key.startswith('block.')]
        self.stem = transport_conv([s.stem for s in sources], maps[streams[0]].merge, torch.ones(2, 1))
        self.stem_bn = transport_norm([s.stem_bn for s in sources], anchors[streams[0]].merge, structured)
        self.pool = copy.deepcopy(source.stem_pool)
        self.blocks = nn.ModuleList()
        self.identity_shortcut_errors = []
        for i, stage in enumerate(source.block_stages[:depth]):
            incoming = maps[streams[source.block_stages[max(0, i - 1)]]]
            outgoing, hidden = maps[streams[stage]], maps[f'branch.{i}']
            originals = [s.blocks[i] for s in sources]
            block = copy.deepcopy(originals[0])
            block.conv1 = transport_conv([b.conv1 for b in originals], hidden.merge, incoming.unmerge)
            block.bn1 = transport_norm([b.bn1 for b in originals], anchors[f'branch.{i}'].merge, structured)
            block.conv2 = transport_conv([b.conv2 for b in originals], outgoing.merge, hidden.unmerge)
            block.bn2 = transport_norm([b.bn2 for b in originals], anchors[streams[stage]].merge, structured)
            if isinstance(block.shortcut, nn.Identity):
                matrix = outgoing.merge @ incoming.unmerge
                identity = torch.eye(len(matrix), dtype=matrix.dtype)
                error = float((matrix - identity).abs().max())
                self.identity_shortcut_errors.append(error)
                if structured and error > 2e-6:
                    raise AssertionError('Structured residual stream lost its identity shortcut')
                if error > 1e-7:
                    block.shortcut = ChannelMap(matrix.to(block.conv1.weight))
            else:
                block.shortcut = nn.Sequential(
                    transport_conv([b.shortcut[0] for b in originals], outgoing.merge, incoming.unmerge),
                    transport_norm([b.shortcut[1] for b in originals], anchors[streams[stage]].merge, structured),
                )
            self.blocks.append(block)
        decoder = maps[streams[-1]].unmerge
        blocks = decoder.split([s.blocks[depth-1].conv2.out_channels for s in sources], dim=0)
        self.heads = nn.ModuleList()
        self.partial = depth < count
        for s, u in zip(sources, blocks):
            if self.partial:
                self.heads.append(Suffix(s, depth, u))
                continue
            head = nn.Linear(u.shape[1], s.head.out_features, device=s.head.weight.device, dtype=s.head.weight.dtype)
            with torch.no_grad():
                head.weight.copy_(s.head.weight.repeat_interleave(s.order, 1) @ u.to(s.head.weight) / s.order)
                head.bias.copy_(s.head.bias)
            self.heads.append(head)

    def forward(self, x, trace=None):
        x = self.pool(self.stem_bn(self.stem(x)).relu())
        if trace is not None:
            trace['stem'] = x
        for i, block in enumerate(self.blocks):
            x = block(x, trace, i)
            if trace is not None:
                trace[f'block.{i}'] = x
        if not self.partial:
            x = x.mean((-3, -2, -1))
            return tuple(head(x) for head in self.heads)
        outputs = []
        for i, suffix in enumerate(self.heads):
            features = {} if trace is not None else None
            outputs.append(suffix(x, features))
            if trace is not None:
                trace.update({f'suffix.{i}.{key}': value for key, value in features.items()})
        return tuple(outputs)

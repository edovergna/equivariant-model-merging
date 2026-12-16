"""Residual prefix merging through the first identity-connected stage.

The stream map is tied through the shared identity-connected blocks. Each
branch has its own hidden map. Decode explicitly BEFORE suffix BN/ReLU.
No compression map is commuted through a nonlinearity as an exact identity.
"""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from merging.reconstruction import fit_decoder
from merging.planar import metrics as study
from common.finite_group import planar_group
from merging.planar.orbit_merging import OrbitBatchNorm, action_orbits, dense_map_checks, fit_equivariant_decoder, quotient_actions
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import ZipMap

METHODS = ("official_scalar", "equal_mean", "fit_half", "fit_full")


def regular_actions(width, group_name="C4"):
    group = planar_group(group_name)
    if width % group.order:
        raise ValueError("Regular width must be divisible by group order")
    return torch.stack(
        [torch.kron(torch.eye(width // group.order), group.left_regular_matrix(g)) for g in range(group.order)]
    )


def scalar_norm(source):
    """Expand native or orbit-tied BN values to scalar vectors, without fitting."""
    if isinstance(source, nn.BatchNorm2d):
        return copy.deepcopy(source)
    if isinstance(source, OrbitBatchNorm):
        banks = [(getattr(source, f"indices_{size}"), bank) for size, bank in source.banks.items()]
        width = source.width
    else:
        bank = next(m for m in source.modules() if isinstance(m, nn.BatchNorm3d))
        width = source.in_type.size
        banks = [(torch.arange(width, device=bank.weight.device), bank)]
    first = banks[0][1]
    result = nn.BatchNorm2d(
        width,
        eps=first.eps,
        momentum=first.momentum,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    with torch.no_grad():
        for indices, bank in banks:
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(result, name)[indices] = getattr(bank, name).repeat_interleave(
                    len(indices) // bank.num_features
                )
        result.num_batches_tracked.copy_(first.num_batches_tracked)
    return result


def orbit_norm(source, group_name="C4"):
    scalar = scalar_norm(source)
    return OrbitBatchNorm(action_orbits(regular_actions(scalar.num_features, group_name)), scalar)


class ChannelMap(nn.Module):
    """A fixed 1x1 linear map; it remains an actual operation in resource counts."""

    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("matrix", matrix.detach().clone())

    def forward(self, value):
        return F.conv2d(value, self.matrix[:, :, None, None])


class TensorBlock(nn.Module):
    def __init__(self, source, group_name="C4"):
        super().__init__()
        self.bn1, self.bn2 = orbit_norm(source.bn1, group_name), orbit_norm(source.bn2, group_name)
        self.relu1, self.relu2 = nn.ReLU(), nn.ReLU()
        self.conv1, self.conv2 = source.conv1.export(), source.conv2.export()
        self.preactivated_skip = source.shortcut is not None
        self.shortcut = source.shortcut.export() if self.preactivated_skip else nn.Identity()

    def forward(self, value):
        normalized = self.relu1(self.bn1(value))
        branch = self.conv2(self.relu2(self.bn2(self.conv1(normalized))))
        return branch + self.shortcut(normalized if self.preactivated_skip else value)


class TensorResidual(nn.Module):
    """Literal full-filter export with native regular-orbit normalization."""

    def __init__(self, source):
        super().__init__()
        source.eval()
        self.group = source.group
        self.group_order = source.group_order
        self.block_stages = list(source.block_stages)
        self.stage_ends = list(source.stage_ends)
        self.register_buffer("mask", source.mask.mask.detach().clone())
        self.stem = source.stem.export()
        self.blocks = nn.ModuleList(TensorBlock(block, self.group) for block in source.blocks)
        self.final_bn, self.final_relu = orbit_norm(source.final_bn, self.group), nn.ReLU()
        self.head = copy.deepcopy(source.head)

    def readout(self, value):
        value = self.final_relu(self.final_bn(value))
        value = value.reshape(len(value), self.head.in_features, self.group_order, *value.shape[2:]).mean(
            (2, 3, 4)
        )
        return self.head(value)

    def forward(self, images):
        value = self.stem(images * self.mask)
        for block in self.blocks:
            value = block(value)
        return self.readout(value)


def transport_conv(sources, merge, unmerge):
    """M diag(Wa,Wb) U, also supporting a widened uncompressed control."""
    reference = sources[0]
    if any(conv.bias is not None for conv in sources):
        raise ValueError("This source architecture has bias-free convolutions")
    m, u = merge.to(reference.weight), unmerge.to(reference.weight)
    weights = sum(
        torch.einsum("ao,oihw,ib->abhw", mi, conv.weight, ui)
        for mi, conv, ui in zip(m.chunk(2, 1), sources, u.chunk(2, 0))
    )
    result = nn.Conv2d(
        u.shape[1],
        m.shape[0],
        reference.kernel_size,
        stride=reference.stride,
        padding=reference.padding,
        bias=False,
        device=weights.device,
        dtype=weights.dtype,
    )
    with torch.no_grad():
        result.weight.copy_(weights)
    return result


def transport_norm(sources, merge, actions):
    banks = [scalar_norm(source) for source in sources]
    reference = banks[0]
    result = nn.BatchNorm2d(
        len(merge),
        eps=reference.eps,
        momentum=reference.momentum,
        device=reference.weight.device,
        dtype=reference.weight.dtype,
    )
    with torch.no_grad():
        for name in ("weight", "bias", "running_mean", "running_var"):
            values = torch.cat([getattr(bank, name) for bank in banks])
            getattr(result, name).copy_(merge.to(values) @ values)
        result.num_batches_tracked.copy_(
            torch.stack([bank.num_batches_tracked for bank in banks]).double().mean()
        )
    return result if actions is None else OrbitBatchNorm(action_orbits(actions), result)


def residual_topology(source):
    """Recover three stage boundaries from exported block channel widths."""
    widths = [block.conv2.out_channels for block in source.blocks]
    starts = [0] + [i for i in range(1, len(widths)) if widths[i] != widths[i - 1]]
    if len(starts) != 3:
        raise ValueError("Expected three residual stages with distinct widths")
    ends = starts[1:] + [len(widths)]
    stages = [stage for stage, (start, end) in enumerate(zip(starts, ends)) for _ in range(start, end)]
    return stages, [end - 1 for end in ends]


class ResidualBackboneMerge(nn.Module):
    """One stem, three shared residual stages and final BN/ReLU; linear task heads only.

    Map order: three stage streams, then one branch-hidden interface per block.
    Original group averaging and final unmerge are absorbed into each head.
    """

    def __init__(self, sources, maps, actions=None, normalization_maps=None):
        super().__init__()
        stages, ends = residual_topology(sources[0])
        if len(maps) != 3 + len(stages) or any(residual_topology(s) != (stages, ends) for s in sources):
            raise ValueError("Full merge requires matching three-stage sources and one hidden map per block")
        self.block_stages, self.stage_ends = stages, ends
        self.group = sources[0].group
        self.group_order = sources[0].group_order
        if any(source.group != self.group for source in sources):
            raise ValueError("Source groups differ")
        norm = maps if normalization_maps is None else normalization_maps
        self.register_buffer("mask", sources[0].mask.detach().clone())
        self.stem = transport_conv([s.stem for s in sources], maps[0].merge,
                                   torch.eye(sources[0].stem.in_channels).repeat(2, 1))
        if actions is not None:
            self.register_buffer("stream_actions", actions[2].detach().clone())
            for stage in range(3):
                self.register_buffer(f"stage_actions_{stage}", actions[stage].detach().clone())
        self.blocks = nn.ModuleList()
        for index, stage in enumerate(self.block_stages):
            input_stage = self.block_stages[index - 1] if index else 0
            incoming, outgoing, hidden = maps[input_stage], maps[stage], maps[3 + index]
            block = copy.deepcopy(sources[0].blocks[index])
            block.bn1 = transport_norm([s.blocks[index].bn1 for s in sources], norm[input_stage].merge,
                                       None if actions is None else actions[input_stage])
            block.conv1 = transport_conv([s.blocks[index].conv1 for s in sources], hidden.merge, incoming.unmerge)
            block.bn2 = transport_norm([s.blocks[index].bn2 for s in sources], norm[3 + index].merge,
                                       None if actions is None else actions[3 + index])
            block.conv2 = transport_conv([s.blocks[index].conv2 for s in sources], outgoing.merge, hidden.unmerge)
            if block.preactivated_skip:
                block.shortcut = transport_conv([s.blocks[index].shortcut for s in sources],
                                                outgoing.merge, incoming.unmerge)
            else:
                block.shortcut = ChannelMap((outgoing.merge @ incoming.unmerge).to(block.conv1.weight))
            self.blocks.append(block)
        self.final_bn = transport_norm([s.final_bn for s in sources], norm[2].merge,
                                       None if actions is None else actions[2])
        self.final_relu = nn.ReLU()
        self.heads = nn.ModuleList()
        for source, decoder in zip(sources, maps[2].unmerge.chunk(2, 0)):
            # P_source averages each complete source group field. Spatial mean
            # commutes with P_source U, with no intervening nonlinear operation.
            weight = source.head.weight.detach().repeat_interleave(self.group_order, dim=1) / self.group_order
            weight = weight @ decoder.to(weight)
            head = nn.Linear(weight.shape[1], source.head.out_features, device=weight.device, dtype=weight.dtype)
            with torch.no_grad():
                head.weight.copy_(weight)
                head.bias.copy_(source.head.bias)
            self.heads.append(head)

    def shared_features(self, images):
        value = self.stem(images * self.mask)
        for block in self.blocks:
            value = block(value)
        return self.final_relu(self.final_bn(value))

    def forward(self, images, task=None):
        pooled = self.shared_features(images).mean((-2, -1))
        if task is not None:
            return self.heads[{"a": 0, "b": 1}[task]](pooled)
        return torch.cat([head(pooled) for head in self.heads], 1)


def backbone_control_maps(source, uncompressed=False):
    widths = [source.blocks[i].conv2.out_channels for i in residual_topology(source)[1]]
    widths += [b.conv1.out_channels for b in source.blocks]
    return [control_maps(width, uncompressed, interfaces=1)[0] for width in widths]


class ResidualStagePrefixMerge(ResidualBackboneMerge):
    """Frozen stage maps through any block; decode before retained source BN/ReLU.

    At full depth only each source's final BN/ReLU/pooling/head remains.
    This isolates the final shared normalization from backbone compression.
    """

    def __init__(self, sources, maps, blocks, actions=None, normalization_maps=None):
        if blocks not in range(1, len(sources[0].blocks) + 1):
            raise ValueError("Invalid shared residual block count")
        super().__init__(sources, maps, actions, normalization_maps)
        self.shared_blocks = blocks
        self.blocks = self.blocks[:blocks]
        del self.final_bn, self.final_relu, self.heads
        self.joint_score_policy="task_softmax"
        stage = self.block_stages[blocks - 1]
        if actions is not None:
            self.stream_actions = actions[stage].detach().clone()
            for unused in range(stage + 1, 3):
                delattr(self, f"stage_actions_{unused}")
        self.suffixes = nn.ModuleList()
        for origin, source in enumerate(sources):
            tail = copy.deepcopy(source)
            del tail.stem, tail.mask
            tail.blocks = tail.blocks[blocks:]
            tail.decoder = ChannelMap(maps[stage].unmerge.chunk(2, 0)[origin].to(source.stem.weight))
            self.suffixes.append(tail)

    def shared_features(self, images):
        value = self.stem(images * self.mask)
        for block in self.blocks:
            value = block(value)
        return value

    def forward(self, images, task=None):
        shared = self.shared_features(images)
        outputs = []
        for index in range(2) if task is None else [{"a": 0, "b": 1}[task]]:
            tail = self.suffixes[index]
            value = tail.decoder(shared)
            for block in tail.blocks:
                value = block(value)
            outputs.append(tail.readout(value))
        return torch.cat(outputs, 1) if task is None else outputs[0]


@torch.inference_mode()
def backbone_checks(native, sources, images):
    group_name = sources[0].group
    checks = {}
    for index, (a, b) in enumerate(zip(native, sources)):
        error = 0.
        for _, action in symmetry_actions(group_name):
            torch.testing.assert_close(a(action(images)), b(action(images)), atol=3e-5, rtol=3e-4)
            error = max(error, float((a(action(images))-b(action(images))).abs().max()))
        checks[f"source_{index}_export_max_logit_error"] = error
    fixtures = [("uncompressed", sources, True)] + [
        (f"oracle_duplicate_source_{i}", [source, source], False) for i, source in enumerate(sources)]
    for name, pair, uncompressed in fixtures:
        maps = backbone_control_maps(pair[0], uncompressed)
        actions = [quotient_actions(m.unmerge, group_name) for m in maps]
        model = ResidualBackboneMerge(pair, maps, actions).to(images.device).eval()
        if hasattr(model, "suffixes") or hasattr(model, "sources") or len(model.blocks) != len(sources[0].blocks):
            raise AssertionError("Full merge retained source backbones")
        for _, action in symmetry_actions(group_name):
            expected = torch.cat([source(action(images)) for source in pair], 1)
            torch.testing.assert_close(model(action(images)), expected, atol=4e-5, rtol=4e-4)
        checks[f"{name}_passed"] = True
    return checks


@torch.inference_mode()
def collect_backbone_statistics(sources, loader, device, examples, samples_per_batch=512, location="output", rotations=True):
    if location not in ("input", "output"):
        raise ValueError("Expected input/output stage stream sites")
    values, handles = {}, []
    stages, ends = residual_topology(sources[0])
    widths = [sources[0].blocks[i].conv2.out_channels for i in ends]
    widths += [b.conv1.out_channels for b in sources[0].blocks]
    records = [dict(sum=torch.zeros(2*w, dtype=torch.float64),
                    product=torch.zeros(2*w, 2*w, dtype=torch.float64), count=0) for w in widths]
    for origin, source in enumerate(sources):
        source.eval()
        stream = ([source.blocks[i].relu1 for i in (0, ends[0] + 2, ends[1] + 2)] if location == "input" else
                  [source.blocks[ends[0] + 1].relu1, source.blocks[ends[1] + 1].relu1, source.final_relu])
        for index, module in enumerate(stream + [b.relu2 for b in source.blocks]):
            handles.append(module.register_forward_hook(
                lambda _m, _i, output, key=(origin,index): values.__setitem__(key,output)))
    seen = 0
    try:
        for images, _ in loader:
            if seen == examples:
                break
            images = images[:examples-seen].to(device)
            for _, action in (symmetry_actions(sources[0].group) if rotations else symmetry_actions(sources[0].group)[:1]):
                for source in sources:
                    source(action(images))
                for index, record in enumerate(records):
                    rows = [values[i,index].permute(0,2,3,1).flatten(0,2) for i in range(2)]
                    selected = torch.linspace(0,len(rows[0])-1,min(len(rows[0]),samples_per_batch),device=device).long()
                    joint = torch.cat([row[selected] for row in rows],1).double()
                    record["sum"] += joint.sum(0).cpu()
                    record["product"] += (joint.T @ joint).cpu()
                    record["count"] += len(joint)
            seen += len(images)
    finally:
        for handle in handles:
            handle.remove()
    if seen != examples:
        raise ValueError("Insufficient training calibration images")
    return records


def canonical_regular_map(mapping, group_name="C4"):
    """Order every free output orbit as G, giving exactly I_fields x rho_reg."""
    size = planar_group(group_name).order
    actions = quotient_actions(mapping.unmerge, group_name)
    orbits = action_orbits(actions)
    if any(len(orbit) != size for orbit in orbits):
        raise ValueError("Canonical regular output requires only four-coordinate orbits" if size == 4
                         else f"Canonical regular output requires only {size}-coordinate free group orbits")
    order = torch.tensor([int(actions[g, :, min(orbit)].argmax())
                          for orbit in orbits for g in range(size)], dtype=torch.long)
    if len(set(order.tolist())) != len(order):
        raise AssertionError("Regular orbit enumeration is not a coordinate permutation")
    result = ZipMap(mapping.merge.index_select(0, order), mapping.unmerge.index_select(1, order),
                    dict(mapping.metadata, output_action=f"canonical regular {group_name}",
                         canonical_output_order=order.tolist()))
    torch.testing.assert_close(quotient_actions(result.unmerge, group_name), regular_actions(len(order), group_name),
                               atol=0, rtol=0)
    return result


def regular_map_audit(mapping, group_name="C4"):
    """Check full intertwiners and identity-row weight sharing for every group-order square block."""
    m, u = mapping.merge, mapping.unmerge
    checks = dense_map_checks(m, u, regular_actions(len(m), group_name), group_name)
    group = planar_group(group_name)
    size = group.order
    for name, matrix in (("merge", m), ("unmerge", u)):
        blocks = matrix.reshape(matrix.shape[0] // size, size, matrix.shape[1] // size, size)
        first_rows = blocks[:, 0]
        error = max(float((blocks[:, g] - first_rows.index_select(-1, group.left_action_indices(g))).abs().max())
                    for g in range(size))
        if error > 2e-6:
            raise AssertionError(f"{name} violates regular identity-row weight sharing")
        checks[f"{name}_identity_row_max_error"] = error
        checks[f"{name}_multiphase_blocks"] = int(((first_rows.abs() > 1e-7).sum(-1) > 1).sum())
        checks[f"{name}_active_blocks"] = int((first_rows.abs().amax(-1) > 1e-7).sum())
    return dict(checks, output_fields=len(m) // size, output_orbit_sizes=[size] * (len(m) // size),
                output_representation="exact canonical I_fields tensor rho_regular",
                coefficient_family="arbitrary real right-group-convolution blocks; identity row determines remaining rows")


def fit_scalar_maps(records, reference, ridge=1e-4, partition_name="official scalar ZipIt", symmetrize=True, group_name="C4"):
    """Fit frozen scalar partitions with the same Q/ridge as EqZipIt.

    The official decoder is binary. Its merge uses an epsilon in cluster-size
    normalization; retain that baseline verbatim and use exact cluster means
    as the regression anchor. BN affine initialization remains the official M.
    No output action or intertwining constraint is imposed on the fitted maps.
    Unconstrained Ward uses the same solver with its own mean/copy anchor.
    """
    if len(records) != len(reference):
        raise ValueError("Expected one frozen scalar partition per activation record")
    result = []
    for record, mapping in zip(records, reference):
        raw = record["product"].double().cpu() / record["count"]
        if symmetrize:
            rho = regular_actions(len(raw), group_name).double()
            moment = sum(action @ raw @ action.T for action in rho) / len(rho)
        else:
            moment = raw
        m, u, fitted = fit_decoder(moment, mapping.unmerge, strength=1.0, ridge=ridge)
        torch.testing.assert_close(m @ u, torch.eye(len(m), dtype=m.dtype), atol=1e-8, rtol=1e-8)
        result.append(ZipMap(m.float(), u.float(), dict(
            **fitted, matcher=f"{partition_name} partition plus anchored residual regression",
            partition_frozen=True, equivariance_guaranteed=False,
            moment=(f"same {group_name}-averaged uncentered second moment as equivariant fitting" if symmetrize
                    else "raw uncentered second moment; no coordinate symmetrization"),
            normalization=f"frozen {partition_name} mean map; ordinary scalar BatchNorm",
            merge_anchor_max_difference=float(
                (mapping.merge.double() - (mapping.unmerge.double() / mapping.unmerge.sum(0)).T).abs().max()),
        )))
    return result


def control_maps(width, uncompressed=False, interfaces=2):
    if uncompressed:
        m, u = torch.eye(2 * width), torch.eye(2 * width)
    else:
        u = torch.eye(width).repeat(2, 1)
        m = u.T / 2
    return [ZipMap(m.clone(), u.clone(), {}) for _ in range(interfaces)]


BENCHMARK_METHODS = ("official_scalar", "scalar_fit_full", "regular_equal", "regular_full")
MATCHED_METHODS = ("official_scalar", "scalar_fit_full", "ward_fit_full", "regular_full")
BENCHMARK_NAMES = {"model_a": "Model A", "model_b": "Model B", "official_scalar": "ZipIt",
                   "scalar_fit_full": "ZipIt + reconstruction fit", "regular_full": "Equivariant ZipIt",
                   "ward_fit_full": "Unconstrained Ward + reconstruction fit",
                   "regular_equal": "Equivariant equal mean (ablation)"}


NORM_VARIANTS = ("baseline", "transported_diagonal", "transported_full")

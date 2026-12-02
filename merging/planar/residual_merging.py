"""Residual prefix merging through the first identity-connected stage.

The stream map is tied through the shared identity-connected blocks. Each
branch has its own hidden map. Decode explicitly BEFORE suffix BN/ReLU.
No compression map is commuted through a nonlinearity as an exact identity.
"""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset

from common.runtime import inference_flops, save_checkpoint, seed_everything, write_json
from common.reconstruction import fit_decoder
from common.zipit_reference import official, audit_resnet_transport
from experiments.planar import task_study as study
from experiments.planar.data import training_data
from experiments.planar.finite_group import planar_group
from experiments.planar.orbit_merging import (
    OrbitBatchNorm,
    action_orbits,
    dense_map_checks,
    fit_equivariant_decoder,
    orbit_ward,
    scalar_ward,
    quotient_actions,
    load_orbit_maps,
)
from experiments.planar.residual import ROOT, build_residual_model, load_config
from training.planar.runtime import checkpoint_sha256, make_loader, symmetry_actions
from merging.planar.zipit import ZipMap, recalibrate_batch_norm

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


class FixedAffineNorm(ChannelMap):
    """Frozen evaluation-BN transport, including cross-channel coefficients.

    This has fixed affine semantics in either module mode. It does not claim
    to reproduce a training-mode BatchNorm operation.
    """

    def __init__(self, matrix, bias):
        super().__init__(matrix)
        self.register_buffer("bias", bias.detach().clone())

    def forward(self, value):
        return F.conv2d(value, self.matrix[:, :, None, None], self.bias)


def bn_evaluation_affine(source):
    """Expand source evaluation BN as diagonal scales and offsets, in FP64."""
    bank = scalar_norm(source)
    scale = bank.weight.detach().double().cpu() / (bank.running_var.detach().double().cpu() + bank.eps).sqrt()
    bias = bank.bias.detach().double().cpu() - scale * bank.running_mean.detach().double().cpu()
    return scale, bias


def transported_bn_affine(sources, mapping, actions=None):
    """M D_source U, M b_source; roundoff-only group projection if assigned."""
    vectors = [bn_evaluation_affine(source) for source in sources]
    scale, bias = (torch.cat([row[i] for row in vectors]) for i in (0, 1))
    m, u = mapping.merge.detach().double().cpu(), mapping.unmerge.detach().double().cpu()
    matrix, offset = (m * scale[None, :]) @ u, m @ bias
    symmetry_change = 0.
    if actions is not None:
        rho = actions.double().cpu()
        symmetric = sum(g @ matrix @ g.T for g in rho) / len(rho)
        invariant = sum(g @ offset for g in rho) / len(rho)
        symmetry_change = max(float((symmetric-matrix).norm()/matrix.norm().clamp_min(1e-30)),
                              float((invariant-offset).norm()/offset.norm().clamp_min(1e-30)))
        if symmetry_change > 2e-6:
            raise AssertionError("Affine transport needs more than roundoff group correction")
        matrix, offset = symmetric, invariant
    if not torch.isfinite(matrix).all() or not torch.isfinite(offset).all():
        raise AssertionError("Nonfinite transported normalization")
    metadata = dict(group_projection_relative_change=symmetry_change,
                    off_diagonal_relative_norm=float((matrix-torch.diag(matrix.diag())).norm()/matrix.norm().clamp_min(1e-30)),
                    source_operation="evaluation BN D x+b", target_operation="M D U z+M b",
                    labels_used=False, fitted=False)
    return matrix.float(), offset.float(), metadata


@torch.no_grad()
def set_bn_evaluation_affine(module, scale, bias):
    """Change gamma/beta only, retaining running moments and orbit tying."""
    scalar = scalar_norm(module)
    a, b = scale.double().cpu(), bias.double().cpu()
    weight = a * (scalar.running_var.detach().double().cpu() + scalar.eps).sqrt()
    offset = b + a * scalar.running_mean.detach().double().cpu()
    if isinstance(module, nn.BatchNorm2d):
        module.weight.copy_(weight.to(module.weight))
        module.bias.copy_(offset.to(module.bias))
    elif isinstance(module, OrbitBatchNorm):
        for size, bank in module.banks.items():
            indices = getattr(module, f"indices_{size}").cpu()
            for name, values in (("weight", weight), ("bias", offset)):
                grouped = values[indices].reshape(bank.num_features, int(size))
                tied = grouped.mean(1)
                torch.testing.assert_close(grouped, tied[:, None].expand_as(grouped), atol=2e-5, rtol=2e-5)
                getattr(bank, name).copy_(tied.to(getattr(bank, name)))
    else:
        raise ValueError("Expected exported scalar or orbit BatchNorm")
    actual_a, actual_b = bn_evaluation_affine(module)
    torch.testing.assert_close(actual_a, a, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_b, b, atol=2e-5, rtol=2e-5)


def correct_block6_bn1(model, sources, mapping, mode, actions=None):
    """One-site intervention. No calibration, other parameter changes or fitting."""
    if mode not in ("baseline", "transported_diagonal", "transported_full"):
        raise ValueError("Unknown normalization intervention")
    matrix, bias, metadata = transported_bn_affine([s.blocks[5].bn1 for s in sources], mapping, actions)
    current = model.blocks[5].bn1
    if mode == "transported_diagonal":
        set_bn_evaluation_affine(current, matrix.diag(), bias)
    elif mode == "transported_full":
        template = scalar_norm(current).weight
        model.blocks[5].bn1 = FixedAffineNorm(matrix.to(template), bias.to(template))
    if mode == "transported_full":
        actual_matrix = model.blocks[5].bn1.matrix.detach().double().cpu()
        actual_bias = model.blocks[5].bn1.bias.detach().double().cpu()
    else:
        a, b = bn_evaluation_affine(current)
        actual_matrix, actual_bias = torch.diag(a), b
    target_matrix = torch.diag(matrix.diag()) if mode == "transported_diagonal" else matrix
    metadata.update(mode=mode,
        target_matrix_relative_error=float((actual_matrix-target_matrix.double()).norm()/target_matrix.double().norm().clamp_min(1e-30)),
        target_bias_max_absolute_error=float((actual_bias-bias.double()).abs().max()),
        target_bias_relative_error=(float((actual_bias-bias.double()).norm()/bias.double().norm())
                                    if bias.double().norm() > 1e-10 else None))
    return matrix, bias, metadata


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
        if hasattr(source,"class_vectors"):
            self.register_buffer("class_vectors",source.class_vectors.detach().clone())
            self.register_buffer("task_indices",source.task_indices.detach().clone())
            self.logit_scale=source.logit_scale

    def embedding_readout(self, value):
        value = self.final_relu(self.final_bn(value))
        value = value.reshape(len(value), self.head.in_features, self.group_order, *value.shape[2:]).mean(
            (2, 3, 4)
        )
        return self.head(value)

    def encode_images(self, images):
        value = self.stem(images * self.mask)
        for block in self.blocks:
            value = block(value)
        return self.embedding_readout(value)

    def all_class_logits(self,images):
        if not hasattr(self,"class_vectors"):
            raise ValueError("Ordinary five-class source has no global prototype bank")
        return prototype_logits(self.encode_images(images),self.class_vectors,self.logit_scale)

    def readout(self,value):
        embedding=self.embedding_readout(value)
        if hasattr(self,"class_vectors"):
            return prototype_logits(embedding,self.class_vectors,self.logit_scale).index_select(-1,self.task_indices)
        return embedding

    def forward(self,images):
        embedding=self.encode_images(images)
        if hasattr(self,"class_vectors"):
            return prototype_logits(embedding,self.class_vectors,self.logit_scale).index_select(-1,self.task_indices)
        return embedding


def prototype_logits(embedding,vectors,scale):
    return scale*(F.normalize(embedding,dim=-1,eps=1e-12)@vectors.T)


class PrototypeSourceReadout(nn.Module):
    joint_score_policy="shared_prototype_cosine"
    def __init__(self,source):
        super().__init__()
        self.source=source
    def forward(self,images):
        return self.source.all_class_logits(images)


class PrototypeEmbeddingReference(nn.Module):
    """Output-only averaging reference, retaining both source computations."""
    joint_score_policy="shared_prototype_cosine"
    def __init__(self,sources):
        super().__init__()
        self.sources=nn.ModuleList(sources)
    def forward(self,images):
        embedding=sum(source.encode_images(images) for source in self.sources)/len(self.sources)
        return prototype_logits(embedding,self.sources[0].class_vectors,self.sources[0].logit_scale)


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
        prototype=hasattr(sources[0],"class_vectors")
        if any(hasattr(source,"class_vectors")!=prototype for source in sources):
            raise ValueError("Cannot mix prototype and ordinary source readouts")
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
        if prototype:
            torch.testing.assert_close(sources[0].class_vectors,sources[1].class_vectors,atol=0,rtol=0)
            if sources[0].logit_scale!=sources[1].logit_scale:
                raise ValueError("Prototype logit scales differ")
            self.register_buffer("class_vectors",sources[0].class_vectors.detach().clone())
            self.logit_scale=sources[0].logit_scale
            self.joint_score_policy="shared_prototype_cosine"
            # Common trivial output coordinates: M_out = .5 [I_512 I_512].
            shared=copy.deepcopy(self.heads[0])
            with torch.no_grad():
                shared.weight.copy_(sum(head.weight for head in self.heads)/2)
                shared.bias.copy_(sum(head.bias for head in self.heads)/2)
            self.heads=nn.ModuleList([shared])

    def shared_features(self, images):
        value = self.stem(images * self.mask)
        for block in self.blocks:
            value = block(value)
        return self.final_relu(self.final_bn(value))

    def forward(self, images, task=None):
        pooled = self.shared_features(images).mean((-2, -1))
        if hasattr(self,"class_vectors"):
            logits=prototype_logits(self.heads[0](pooled),self.class_vectors,self.logit_scale)
            return logits if task is None else logits[:,list(study.TASKS[task])]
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
def stage_prefix_checks(sources, images):
    checks = {}
    fixtures = [("uncompressed", sources, True)] + [
        (f"oracle_source_{i}", [source, source], False) for i, source in enumerate(sources)]
    for name, pair, uncompressed in fixtures:
        maps = backbone_control_maps(pair[0], uncompressed)
        actions = [quotient_actions(m.unmerge, "C4") for m in maps]
        for blocks in range(2, 7):
            model = ResidualStagePrefixMerge(pair, maps, blocks, actions).to(images.device).eval()
            for _, action in symmetry_actions("C4"):
                torch.testing.assert_close(model(action(images)), torch.cat([s(action(images)) for s in pair], 1),
                                           atol=5e-5, rtol=5e-4)
            checks[f"{name}_block{blocks}_passed"] = True
    return checks


def tensor_block_trace(block, incoming):
    bn1 = block.bn1(incoming)
    preactivation = block.relu1(bn1)
    conv1 = block.conv1(preactivation)
    bn2 = block.bn2(conv1)
    hidden = block.relu2(bn2)
    main = block.conv2(hidden)
    skip = block.shortcut(preactivation if block.preactivated_skip else incoming)
    return dict(incoming=incoming, bn1=bn1, preactivation=preactivation, conv1=conv1,
                bn2=bn2, hidden=hidden, main=main, skip=skip, output=main + skip)


@torch.inference_mode()
def component_reconstruction(model, sources, maps, loader, device, examples=128, reported_blocks=None):
    """Source reconstruction at each operation, with/without propagated errors.

    Teacher forcing uses M_in [x_A;x_B] as this block's input, while retaining
    its actual transported weights and calibrated BN. Map-only error is U M x.
    These are representation diagnostics, not task-loss attribution proofs.
    """
    if len(model.blocks) != 6:
        raise ValueError("Component audit requires all six shared blocks")
    model.eval()
    for source in sources:
        source.eval()
    totals, seen = {}, 0
    selected = set(range(7)) if reported_blocks is None else set(reported_blocks)
    if not selected or not selected <= set(range(7)):
        raise ValueError("Component report blocks must be selected from 0..6")

    def apply(matrix, value):
        return F.conv2d(value, matrix.to(value)[:, :, None, None])

    def add(block, component, reference, propagated, local, mapping):
        key = (block, component)
        row = totals.setdefault(key, dict(target_energy=0., propagated_sse=0., single_block_sse=0.,
                                           map_only_sse=0., coordinates=0))
        decoded = apply(mapping.unmerge, propagated)
        teacher = apply(mapping.unmerge, local)
        projected = apply(mapping.unmerge, apply(mapping.merge, reference))
        row["target_energy"] += float(reference.double().square().sum())
        row["propagated_sse"] += float((decoded.double() - reference.double()).square().sum())
        row["single_block_sse"] += float((teacher.double() - reference.double()).square().sum())
        row["map_only_sse"] += float((projected.double() - reference.double()).square().sum())
        row["coordinates"] += reference.numel()

    for images, _ in loader:
        if seen == examples:
            break
        images = images[:examples-seen].to(device)
        for _, action in symmetry_actions("C4"):
            image = action(images)
            natural = [source.stem(image * source.mask) for source in sources]
            actual = model.stem(image * model.mask)
            reference = torch.cat(natural, 1)
            if 0 in selected:
                add(0, "stem", reference, actual, apply(maps[0].merge, reference), maps[0])
            for index, block in enumerate(model.blocks):
                stage = index // 2
                incoming_stage = stage - 1 if index in (2, 4) else stage
                source_traces = [tensor_block_trace(source.blocks[index], value)
                                 for source, value in zip(sources, natural)]
                propagated = tensor_block_trace(block, actual)
                reference_input = torch.cat([trace["incoming"] for trace in source_traces], 1)
                local = tensor_block_trace(block, apply(maps[incoming_stage].merge, reference_input))
                assignments = dict(incoming=incoming_stage, bn1=incoming_stage, preactivation=incoming_stage,
                                   conv1=3+index, bn2=3+index, hidden=3+index, main=stage, skip=stage, output=stage)
                if index+1 in selected:
                    for component, map_index in assignments.items():
                        target = torch.cat([trace[component] for trace in source_traces], 1)
                        add(index+1, component, target, propagated[component], local[component], maps[map_index])
                natural = [trace["output"] for trace in source_traces]
                actual = propagated["output"]
        seen += len(images)
    if seen != examples:
        raise ValueError("Insufficient training images for component diagnostics")
    return dict(examples=seen, actions=4, labels_used=False, rows=[dict(
        block=block, component=component, **values,
        propagated_reconstruction_mse_ratio=values["propagated_sse"] / max(values["target_energy"], 1e-30),
        single_block_reconstruction_mse_ratio=values["single_block_sse"] / max(values["target_energy"], 1e-30),
        map_only_reconstruction_mse_ratio=values["map_only_sse"] / max(values["target_energy"], 1e-30),
    ) for (block, component), values in totals.items()])


@torch.inference_mode()
def backbone_equivariance(model, images):
    values, handles = {}, []
    for stage, index in enumerate((1, 3, 5)):
        handles.append(model.blocks[index].register_forward_hook(
            lambda _m, _i, output, key=stage: values.__setitem__(key, output.detach().clone())))
    try:
        model.shared_features(images)
        reference = dict(values)
        errors = []
        for g, (_, action) in enumerate(symmetry_actions(model.group)):
            model.shared_features(action(images))
            for stage in range(3):
                rho = (getattr(model, f"stage_actions_{stage}") if hasattr(model, "stream_actions")
                       else regular_actions(reference[stage].shape[1], model.group).to(images.device))
                expected = torch.einsum("ij,bjhw->bihw", rho[g], action(reference[stage]))
                errors.append(dict(stage=stage, element=g,
                                   relative_rms=float((values[stage]-expected).norm()/expected.norm().clamp_min(1e-12))))
        return dict(relative_rms=max(r["relative_rms"] for r in errors), stages=errors,
                    action="assigned permutation" if hasattr(model, "stream_actions") else "canonical regular diagnostic; no guarantee")
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def backbone_checks(native, sources, images):
    group_name = sources[0].group
    checks = {}
    for index, (a, b) in enumerate(zip(native, sources)):
        error = 0.
        for _, action in symmetry_actions(group_name):
            torch.testing.assert_close(a(action(images)), b(action(images)), atol=3e-5, rtol=3e-4)
            if hasattr(a,"class_vectors"):
                torch.testing.assert_close(a.encode_images(action(images)),b.encode_images(action(images)),atol=3e-5,rtol=3e-4)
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
            expected = (PrototypeEmbeddingReference(pair)(action(images)) if hasattr(pair[0],"class_vectors")
                        else torch.cat([s(action(images)) for s in pair], 1))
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


class ResidualPrefixMerge(nn.Module):
    """One actual shared prefix; source stem/block parameters are removed from tails."""

    def __init__(self, sources, maps, blocks=1, actions=None, normalization_maps=None):
        super().__init__()
        if blocks not in (0, 1, 2) or len(maps) < max(2, blocks + 1):
            raise ValueError("Supports stem plus up to two identity blocks, with one hidden map per block")
        if any(source.blocks[i].preactivated_skip for source in sources
               for i in range(max(1, blocks))):
            raise ValueError("Shared blocks must have identity source shortcuts")
        self.blocks = blocks
        self.register_buffer("mask", sources[0].mask.detach().clone())
        stream = maps[0]
        norm = maps if normalization_maps is None else normalization_maps
        self.stem = transport_conv([s.stem for s in sources], stream.merge,
                                   torch.eye(sources[0].stem.in_channels).repeat(2, 1))
        if actions is not None:
            self.register_buffer("stream_actions", actions[0].detach().clone())
            self.register_buffer("hidden_actions", actions[1].detach().clone())
        self.block = nn.Identity()
        self.extra_blocks = nn.ModuleList()
        for index in range(blocks):
            hidden = maps[index + 1]
            block = copy.deepcopy(sources[0].blocks[index])
            block.conv1 = transport_conv(
                [s.blocks[index].conv1 for s in sources], hidden.merge, stream.unmerge
            )
            block.conv2 = transport_conv(
                [s.blocks[index].conv2 for s in sources], stream.merge, hidden.unmerge
            )
            block.bn1 = transport_norm(
                [s.blocks[index].bn1 for s in sources],
                norm[0].merge,
                None if actions is None else actions[0],
            )
            block.bn2 = transport_norm(
                [s.blocks[index].bn2 for s in sources],
                norm[index + 1].merge,
                None if actions is None else actions[index + 1],
            )
            # Use literal M U, including the official matcher's epsilon coefficients.
            block.shortcut = ChannelMap((stream.merge @ stream.unmerge).to(block.conv1.weight))
            block.preactivated_skip = False
            if index == 0:
                self.block = block
            else:
                self.extra_blocks.append(block)
        self.suffixes = nn.ModuleList()
        for index, source in enumerate(sources):
            tail = copy.deepcopy(source)
            del tail.stem
            del tail.mask
            tail.blocks = tail.blocks[blocks:]
            tail.decoder = ChannelMap(stream.unmerge.chunk(2, 0)[index].to(source.stem.weight))
            self.suffixes.append(tail)

    def shared_features(self, images):
        value = self.block(self.stem(images * self.mask))
        for block in self.extra_blocks:
            value = block(value)
        return value

    def forward(self, images, task=None):
        shared = self.shared_features(images)
        outputs = []
        for index in range(2) if task is None else [{"a": 0, "b": 1}[task]]:
            tail = self.suffixes[index]
            value = tail.decoder(shared)  # BEFORE its first preactivation BN/ReLU.
            for block in tail.blocks:
                value = block(value)
            outputs.append(tail.readout(value))
        return torch.cat(outputs, 1) if task is None else outputs[0]


@torch.inference_mode()
def collect_statistics(sources, loader, device, examples, samples_per_batch=512,
                       stream_location="input", blocks=1):
    """Natural-source post-BN/ReLU observations; identical sampling for both methods."""
    if stream_location not in ("input", "output"):
        raise ValueError("Stream matching location must be input or output")
    if blocks not in (1, 2):
        raise ValueError("Statistics support one or two identity blocks")
    values, handles = {}, []
    width = 2 * sources[0].stem.out_channels
    records = [
        dict(
            sum=torch.zeros(width, dtype=torch.float64),
            product=torch.zeros(width, width, dtype=torch.float64),
            count=0,
        )
        for _ in range(blocks + 1)
    ]
    for origin, source in enumerate(sources):
        source.eval()
        stream = source.blocks[0 if stream_location == "input" else blocks].relu1
        modules = [stream] + [source.blocks[i].relu2 for i in range(blocks)]
        for index, module in enumerate(modules):
            handles.append(
                module.register_forward_hook(
                    lambda _m, _i, output, key=(origin, index): values.__setitem__(key, output)
                )
            )
    seen = 0
    try:
        for images, _ in loader:
            if seen == examples:
                break
            images = images[: examples - seen].to(device)
            for _, action in symmetry_actions("C4"):
                for source in sources:
                    # Only execute the source prefix needed by these hooks.
                    value = source.stem(action(images) * source.mask)
                    for index in range(blocks):
                        value = source.blocks[index](value)
                    if stream_location == "output":
                        source.blocks[blocks].relu1(source.blocks[blocks].bn1(value))
                for index, record in enumerate(records):
                    rows = [values[i, index].permute(0, 2, 3, 1).flatten(0, 2) for i in range(2)]
                    selected = torch.linspace(
                        0, len(rows[0]) - 1, min(len(rows[0]), samples_per_batch), device=device
                    ).long()
                    joint = torch.cat([row[selected] for row in rows], 1).double()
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


def make_maps(records, settings, regular_only=False, group_name="C4"):
    scalar = study.make_maps(records, "official_scalar", settings["alpha"], settings["beta"], group_name=group_name)
    equal = [orbit_ward(study.similarities(r, group_name)[0], len(r["sum"]) // 2, regular_only=regular_only, group_name=group_name)
             for r in records]
    if regular_only:
        equal = [canonical_regular_map(mapping, group_name) for mapping in equal]
    actions = [quotient_actions(mapping.unmerge, group_name) for mapping in equal]
    variants = dict(official_scalar=scalar, equal_mean=equal)
    for name, strength in (("fit_half", 0.5), ("fit_full", 1.0)):
        variants[name] = [
            fit_equivariant_decoder(r, m, group_name, strength, settings["relative_ridge"])
            for r, m in zip(records, equal)
        ]
    for method, maps in variants.items():
        if method != "official_scalar":
            for mapping, action in zip(maps, actions):
                dense_map_checks(mapping.merge, mapping.unmerge, action, group_name)
                if regular_only:
                    mapping.metadata["output_action"] = f"canonical regular {group_name}"
                    mapping.metadata["regular_audit"] = regular_map_audit(mapping, group_name)
    return variants, actions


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


@torch.inference_mode()
def structural_checks(native, sources, images, max_blocks=1):
    result = {}
    for index, (source, exported) in enumerate(zip(native, sources)):
        error = 0.0
        for _, action in symmetry_actions("C4"):
            actual, expected = exported(action(images)), source(action(images))
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
            error = max(error, float((actual - expected).abs().max()))
        result[f"source_{index}_export_max_logit_error"] = error
    for blocks in range(max_blocks + 1):
        maps = control_maps(sources[0].stem.out_channels, True, max_blocks + 1)
        actions = [quotient_actions(m.unmerge, "C4") for m in maps]
        model = ResidualPrefixMerge(sources, maps, blocks, actions).to(images.device).eval()
        for _, action in symmetry_actions("C4"):
            expected = torch.cat([s(action(images)) for s in sources], 1)
            torch.testing.assert_close(model(action(images)), expected, atol=3e-5, rtol=3e-4)
        result[f"uncompressed_{blocks}_passed"] = True
        for index, source in enumerate(sources):
            maps = control_maps(source.stem.out_channels, interfaces=max_blocks + 1)
            actions = [quotient_actions(m.unmerge, "C4") for m in maps]
            model = (
                ResidualPrefixMerge([source, source], maps, blocks, actions)
                .to(images.device)
                .eval()
            )
            for _, action in symmetry_actions("C4"):
                expected = source(action(images)).repeat(1, 2)
                torch.testing.assert_close(model(action(images)), expected, atol=3e-5, rtol=3e-4)
            result[f"oracle_duplicate_source_{index}_{blocks}_passed"] = True
    return result


@torch.inference_mode()
def hidden_equivariance(model, images):
    reference = model.shared_features(images)
    actions = (
        model.stream_actions
        if hasattr(model, "stream_actions")
        else regular_actions(reference.shape[1]).to(images.device)
    )
    errors = []
    for g, (_, action) in enumerate(symmetry_actions("C4")):
        expected = torch.einsum("ij,bjhw->bihw", actions[g], action(reference))
        actual = model.shared_features(action(images))
        errors.append(float((actual - expected).norm() / expected.norm().clamp_min(1e-12)))
    return dict(
        relative_rms=max(errors),
        action=(
            "assigned permutation"
            if hasattr(model, "stream_actions")
            else "canonical regular diagnostic; no guarantee"
        ),
    )


def inputs(config, source, root, device, replicate=0):
    training = config["training"]
    if replicate not in training["seeds"]:
        raise ValueError("Replicate must be in the frozen source config")
    train, validation, split = training_data(root, training)
    if json.loads((source / "split_indices.json").read_text()) != split:
        raise ValueError("Residual source split differs")
    required = config["merging"]["recalibration_examples"]
    generator = torch.Generator().manual_seed(training["split_seed"] + 271828)
    labels, selections = train.dataset.targets, []
    for classes in study.TASKS.values():
        ids = [i for i in split["train"] if int(labels[i]) in classes]
        order = torch.randperm(len(ids), generator=generator)[: (required + 1) // 2]
        selections.append([ids[i] for i in order])
    indices = [i for pair in zip(*selections) for i in pair][:required]
    if len(indices) != required or set(indices) & set(split["validation"]):
        raise ValueError("Invalid or leaking calibration selection")
    cal = make_loader(Subset(train.dataset, indices), training, device, training["split_seed"])
    val = make_loader(validation, training, device, training["split_seed"])
    native, sources, records = [], [], []
    for task in ("a", "b"):
        directory = source / f"endpoints/eq/task_{task}/seed_{replicate}"
        if not (directory / "complete.json").exists():
            raise FileNotFoundError(directory)
        checkpoint = directory / "best.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected_seed = replicate + (10000 if task == "b" else 0)
        if (payload["config"] != training or payload["task"] != task
                or payload["replicate"] != replicate or payload["family"] != "eq"
                or payload["model_seed"] != expected_seed):
            raise ValueError("Residual source recipe, task or replicate differs")
        model, architecture = build_residual_model(config["architecture"], training.get("width_scale", 1.0), group=training.get("group", "C4"), task=task)
        if payload["architecture"] != architecture:
            raise ValueError("Residual architecture differs")
        prototype_expected=model.class_vectors.clone() if hasattr(model,"class_vectors") else None
        model.load_state_dict(payload["state_dict"], strict=True)
        if prototype_expected is not None:
            torch.testing.assert_close(model.class_vectors,prototype_expected,atol=0,rtol=0)
            if model.task_indices.tolist()!=list(study.TASKS[task]):
                raise ValueError("Source prototype task columns differ from its declared task")
        model.to(device).eval()
        native.append(model)
        sources.append(TensorResidual(model).to(device).eval())
        records.append(
            dict(
                task=task,
                seed=payload["model_seed"],
                epoch=payload["epoch"],
                checkpoint=str(checkpoint.resolve()),
                sha256=checkpoint_sha256(checkpoint),
            )
        )
    return native, sources, cal, val, indices, records


def run(config, source, output, root, device, check_only=False,
        stream_location="input", reference=None, regular_only=False, replicate=0,
        max_blocks=1, boundaries=None):
    boundaries = tuple(range(max_blocks + 1)) if boundaries is None else tuple(boundaries)
    if max_blocks not in (1, 2) or not set(boundaries) <= set(range(max_blocks + 1)):
        raise ValueError("Only first-stage identity-block boundaries are supported")
    if regular_only and reference is None:
        raise ValueError("Regular representation comparison requires frozen reference statistics")
    if output.exists():
        raise FileExistsError(f"Choose a fresh residual merge directory: {output}")
    output.mkdir(parents=True)
    seed_everything(0)
    torch.set_num_threads(config["training"]["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, sources, cal, val, indices, source_records = inputs(config, source, root, device, replicate)
    images = next(iter(cal))[0][: config["merging"]["probe_examples"]].to(device)
    checks = structural_checks(native, sources, images, max_blocks)
    write_json(output / "checks.json", checks)
    _, provenance = official()
    write_json(
        output / "protocol.json",
        dict(
            config=config,
            sources=source_records,
            replicate=replicate,
            calibration_indices=indices,
            official=provenance,
            interfaces=dict(
                stream=f"blocks.{0 if stream_location == 'input' else max_blocks}.relu1, tied at stem and all shared residual sums",
                hidden=[f"blocks.{i}.relu2" for i in range(max_blocks)],
            ),
            max_shared_blocks=max_blocks,
            evaluated_boundaries=list(boundaries),
            stream_matching_location=stream_location,
            output_representation="canonical regular" if regular_only else "mixed permutation orbits",
            reference=str(reference.resolve()) if reference is not None else None,
            cached_statistics_sha256=(checkpoint_sha256(reference / "activation_statistics.pt") if regular_only else None),
            statistics="same natural-source post-BN/ReLU samples, all C4 actions, FP64 moments; 512 spatial samples per batch/action",
            adapter="shared stem and identity prefix; actual skip M U at each block; explicit decoder BEFORE suffix BN/ReLU",
            fitting="frozen Ward output actions and equal-mean BN affine initialization; raw-moment anchored regression; no labels or gradients",
            test_evaluated=False,
            check_only=check_only,
            implementation_sha256={
                str(p.relative_to(ROOT)): checkpoint_sha256(p)
                for p in (
                    Path(__file__).resolve(),
                    ROOT / "common/reconstruction.py",
                    ROOT / "common/zipit_reference.py",
                    ROOT / "experiments/planar/orbit_merging.py",
                    ROOT / "experiments/planar/task_study.py",
                )
            },
        ),
    )
    count = (
        min(128, config["merging"]["calibration_examples"])
        if check_only
        else config["merging"]["calibration_examples"]
    )
    statistics = (torch.load(reference / "activation_statistics.pt", weights_only=True)
                  if regular_only else collect_statistics(
                      sources, cal, device, count, config["merging"]["samples_per_batch"], stream_location, max_blocks))
    torch.save(statistics, output / "activation_statistics.pt")
    variants, actions = make_maps(statistics, config["merging"], regular_only)
    reference_rows = None
    if reference is not None:
        old = json.loads((reference / "protocol.json").read_text())
        if old["config"] != config or old["calibration_indices"] != indices:
            raise ValueError("Reference uses different source recipe, merge settings or calibration")
        if [(r["task"], r["seed"], r["sha256"]) for r in old["sources"]] != [
            (r["task"], r["seed"], r["sha256"]) for r in source_records
        ]:
            raise ValueError("Reference source checkpoints differ")
        saved = load_orbit_maps(reference / "maps.pt")
        frozen = {name: [ZipMap(item["merge"], item["unmerge"], item["metadata"])
                         for item in saved[name]] for name in METHODS}
        if not check_only:
            old_stats = torch.load(reference / "activation_statistics.pt", weights_only=True)
            selected = range(len(statistics)) if stream_location == "input" else range(1, len(statistics))
            for index in selected:
                if statistics[index]["count"] != old_stats[index]["count"]:
                    raise ValueError("Reference observation counts differ")
                for key in ("sum", "product"):
                    torch.testing.assert_close(statistics[index][key], old_stats[index][key],
                                               atol=1e-6, rtol=1e-6)
        if regular_only:
            if old.get("stream_matching_location", "input") != stream_location:
                raise ValueError("Cached statistics come from a different matching location")
            variants["official_scalar"] = frozen["official_scalar"]
            reference_rows = {r["label"]: r for r in json.loads((reference / "results.json").read_text())}
            checks["cached_statistics_identical"] = True
            checks["canonical_regular_maps"] = {
                method: [regular_map_audit(m) for m in maps]
                for method, maps in variants.items() if method != "official_scalar"
            }
        elif stream_location == "input":
            variants = frozen
            actions = [quotient_actions(m.unmerge, "C4") for m in frozen["equal_mean"]]
            reference_rows = {r["label"]: r for r in json.loads((reference / "results.json").read_text())}
        else:
            for method in METHODS:
                variants[method][1:] = frozen[method][1:]
            actions[1:] = [quotient_actions(m.unmerge, "C4") for m in frozen["equal_mean"][1:]]
        checks["reference_hidden_maps_frozen"] = not regular_only
        checks["reference_sources_and_calibration_verified"] = True
    elif stream_location != "input":
        raise ValueError("Output matching requires frozen hidden maps from a reference run")
    duplicates = study.automatic_duplicate_audit(
        statistics, config["merging"]["alpha"], [config["merging"]["beta"]]
    )
    # Greedy matching recovery is measured independently, never conflated with oracle transport.
    checks["automatic_official_duplicates"] = duplicates
    checks["automatic_official_duplicates_all_passed"] = all(
        x["recovery_passed"] for x in duplicates
    )
    write_json(output / "checks.json", checks)
    if not checks["automatic_official_duplicates_all_passed"]:
        raise AssertionError("Automatic ZipIt duplicate recovery failed; inspect checks.json")
    if regular_only:
        regular_duplicates = study.automatic_duplicate_audit(
            statistics, config["merging"]["alpha"], [config["merging"]["beta"]],
            matching=lambda correlation, width: canonical_regular_map(
                orbit_ward(correlation, width, regular_only=True)))
        checks["automatic_regular_duplicates"] = regular_duplicates
        checks["automatic_regular_duplicates_all_passed"] = all(r["recovery_passed"] for r in regular_duplicates)
        write_json(output / "checks.json", checks)
        if not checks["automatic_regular_duplicates_all_passed"]:
            raise AssertionError("Automatic regular Ward duplicate recovery failed; inspect checks.json")
    torch.save(
        {
            name: [dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata) for m in maps]
            for name, maps in variants.items()
        },
        output / "maps.pt",
    )
    write_json(output / "actions.json", [a.tolist() for a in actions])

    def build(method, blocks):
        return ResidualPrefixMerge(
            sources,
            variants[method],
            blocks,
            None if method == "official_scalar" else actions,
            variants["equal_mean"] if method.startswith("fit_") else None,
        ).to(device)

    rows = []
    profiles = [(method, blocks) for method in METHODS for blocks in boundaries]
    if not check_only:
        profiles = [("unmerged", None), ("unmerged_bn_reset", None)] + profiles
    for method, blocks in profiles:
        model = (
            study.SourcePair(copy.deepcopy(sources)).to(device)
            if blocks is None
            else build(method, blocks)
        )
        if method != "unmerged":
            seen = recalibrate_batch_norm(
                model,
                cal,
                device,
                (
                    min(128, config["merging"]["recalibration_examples"])
                    if check_only
                    else config["merging"]["recalibration_examples"]
                ),
            )
        else:
            seen = 0
        model.eval()
        label = method if blocks is None else f"{method}_{'stem' if blocks == 0 else f'block{blocks}'}"
        checkpoint = output / f"{label}.pt"
        save_checkpoint(checkpoint, model, dict(method=method, shared_blocks=blocks, config=config))
        restored = (
            study.SourcePair(copy.deepcopy(sources)).to(device)
            if blocks is None
            else build(method, blocks)
        )
        restored.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"],
            strict=True,
        )
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
            if blocks is not None:
                hidden = hidden_equivariance(restored, images)
                if method != "official_scalar" and hidden["relative_rms"] > 2e-5:
                    raise AssertionError(f"Shared hidden equivariance failed: {label}: {hidden}")
            else:
                hidden = None
        if check_only:
            loader = make_loader(Subset(val.dataset, range(32)), config["training"], device, 0)
        else:
            loader = val
        metrics, predictions = study.evaluate(restored, loader, device)
        if (reference_rows is not None and not check_only
                and (not regular_only or method in ("official_scalar", "unmerged", "unmerged_bn_reset"))):
            old = reference_rows[label]
            for key in ("task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "joint_accuracy"):
                if abs(metrics[key] - old[key]) > 1e-8:
                    raise AssertionError(f"Input-location control failed reference reproduction: {label}/{key}")
            old_pred = torch.load(reference / f"{label}_predictions.pt", weights_only=True)
            torch.testing.assert_close(predictions["logits"], old_pred["logits"], atol=3e-5, rtol=3e-4)
            torch.testing.assert_close(predictions["labels"], old_pred["labels"], atol=0, rtol=0)
        if (
            method != "official_scalar"
            and max(r["max_logit_rotation_error"] for r in metrics["tasks"].values()) > 1e-3
        ):
            raise AssertionError(f"Output invariance failed: {label}")
        if blocks is None and method == "unmerged":
            for task in ("a", "b"):
                selected = json.loads(
                    (source / f"endpoints/eq/task_{task}/seed_{replicate}/best_validation.json").read_text()
                )
                if abs(selected["accuracy"] - metrics["tasks"][task]["accuracy"]) > 1e-8:
                    raise AssertionError("Unmerged export changed selected-checkpoint accuracy")
        row = dict(
            label=label,
            stream_matching_location=stream_location,
            representation_family=("source" if blocks is None else "scalar" if method == "official_scalar"
                                   else "regular" if regular_only else "mixed"),
            method=method,
            shared_blocks=blocks,
            shared_convolutions=0 if blocks is None else 1 + 2 * blocks,
            shared_width=None if blocks is None else len(variants[method][0].merge),
            strict_reload_passed=True,
            retained_source_prefixes=(blocks is None),
            bn_reset_examples=seen,
            hidden_equivariance=hidden,
            **metrics,
            **study.resources(restored),
        )
        if not check_only:
            with torch.inference_mode():
                row["inference_flops"] = inference_flops(restored, images[:1])
            row["fixed_map_coefficients"] = sum(
                m.matrix.numel() for m in restored.modules() if isinstance(m, ChannelMap)
            )
            torch.save(predictions, output / f"{label}_predictions.pt")
        rows.append(row)
        write_json(output / "results.json", rows)
        print(
            f"{label}: A={metrics['task_a_accuracy']:.2%} B={metrics['task_b_accuracy']:.2%} mean={metrics['mean_task_accuracy']:.2%} inv={metrics['mean_invariance_error']:.2e}",
            flush=True,
        )
    checks["structural_and_execution_passed"] = True
    write_json(output / "checks.json", checks)
    lines = [
        "# Residual prefix merge",
        "",
        "Selected sources; development validation only. Both heads retained; no retraining.",
        "",
        "| Method | Shared blocks | A | B | Task mean | Joint | Invariance MSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['shared_blocks']} | {row['task_a_accuracy']:.2%} | {row['task_b_accuracy']:.2%} | {row['mean_task_accuracy']:.2%} | {row['joint_accuracy']:.2%} | {row['mean_invariance_error']:.2e} |"
        )
    lines += [
        "",
        "Zero shared blocks means one shared stem, not zero sharing. None means two full sources.",
        "Scalar uses the pinned official matcher with a new preactivation residual adapter, not the original ResNet graph.",
        f"Stream matching location: {stream_location}; the map remains tied through the sum. Dense fits keep equal-mean BN initialization.",
        "Decoders remain before suffix normalization; FLOPs include them and the actual transported skip.",
        f"Automatic official duplicate activation recovery: {checks['automatic_official_duplicates_all_passed']}; oracle gates are separate.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(
        output / "complete.json",
        dict(
            rows=len(rows),
            check_only=check_only,
            test_evaluated=False,
            automatic_official_duplicates_all_passed=checks[
                "automatic_official_duplicates_all_passed"
            ],
        ),
    )


def compare_locations(config, source, output, root, device, reference, check_only=False, replicate=0):
    """Reproduce frozen input control, change stream statistics only, verify hidden maps."""
    if output.exists():
        raise FileExistsError(f"Choose a fresh location comparison directory: {output}")
    output.mkdir(parents=True)
    torch.set_num_threads(config["training"]["threads"])
    audit = audit_resnet_transport(transport_conv, transport_norm)
    write_json(output / "official_graph_audit.json", audit)
    if not audit["all_passed"]:
        raise AssertionError("Official residual graph audit failed")
    rows = []
    for location in ("input", "output"):
        destination = output / location
        run(config, source, destination, root, device, check_only, location, reference, replicate=replicate)
        rows.extend(json.loads((destination / "results.json").read_text()))
    statistics = [torch.load(output / loc / "activation_statistics.pt", weights_only=True)
                  for loc in ("input", "output")]
    for key in ("sum", "product"):
        torch.testing.assert_close(statistics[0][1][key], statistics[1][1][key], atol=0, rtol=0)
    if statistics[0][1]["count"] != statistics[1][1]["count"]:
        raise AssertionError("Hidden observations changed with stream location")
    maps = [load_orbit_maps(output / loc / "maps.pt") for loc in ("input", "output")]
    old_maps = load_orbit_maps(reference / "maps.pt")
    for method in METHODS:
        for key in ("merge", "unmerge"):
            torch.testing.assert_close(maps[0][method][1][key], old_maps[method][1][key], atol=0, rtol=0)
            torch.testing.assert_close(maps[1][method][1][key], old_maps[method][1][key], atol=0, rtol=0)
    if not check_only:
        for method in METHODS:
            for blocks in (0, 1):
                values = [next(r for r in rows if r["stream_matching_location"] == loc
                               and r["method"] == method and r["shared_blocks"] == blocks)
                          for loc in ("input", "output")]
                if values[0]["inference_flops"] != values[1]["inference_flops"]:
                    raise AssertionError("Location comparison changed convolution dimensions/FLOPs")
    write_json(output / "results.json", rows)
    write_json(output / "complete.json", dict(
        rows=len(rows), all_passed=True, check_only=check_only, test_evaluated=False,
        official_graph_audit_passed=True, hidden_statistics_bitwise_identical=True,
        hidden_maps_bitwise_identical=True, input_reference_reproduced=not check_only,
    ))
    lines = ["# Residual stream matching location", "",
             "Only stream matching activations change; branch-hidden maps are frozen from the first experiment.",
             "", "| Method | Shared blocks | Input mean | Output mean | Delta pp | Input joint | Output joint |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        for blocks in (0, 1):
            a, b = [next(r for r in rows if r["stream_matching_location"] == loc
                         and r["method"] == method and r["shared_blocks"] == blocks)
                    for loc in ("input", "output")]
            lines.append(f"| {method} | {blocks} | {a['mean_task_accuracy']:.2%} | {b['mean_task_accuracy']:.2%} | {100*(b['mean_task_accuracy']-a['mean_task_accuracy']):+.2f} | {a['joint_accuracy']:.2%} | {b['joint_accuracy']:.2%} |")
    lines += ["", "Zero blocks means a shared stem; one means the stem plus first identity block.",
              "Output location is blocks.1.relu1: the next BN/ReLU after the first residual sum.",
              "The stream map remains tied at stem and sum; explicit decoder placement is unchanged.",
              "Integration checks use small subsets and do not estimate accuracy." if check_only
              else "Input controls reproduce the saved full validation predictions/accuracies. One pair per dataset; no test evaluation.", ""]
    (output / "report.md").write_text("\n".join(lines))


def compare_representations(config, source, output, root, device, reference, check_only=False, replicate=0):
    """Hold source statistics fixed; compare mixed orbits with exact regular outputs."""
    if output.exists():
        raise FileExistsError(f"Choose a fresh representation comparison directory: {output}")
    previous_complete = json.loads((reference / "complete.json").read_text())
    if previous_complete["check_only"] or not previous_complete["all_passed"]:
        raise ValueError("Representation comparison requires a completed full location reference")
    output.mkdir(parents=True)
    torch.set_num_threads(config["training"]["threads"])
    write_json(output / "protocol.json", dict(
        config=config, reference=str(reference.resolve()),
        output_representation="exact canonical I_6 tensor rho_regular at stream and branch hidden",
        comparison="mixed versus regular output action, with identical cached source activation statistics and widths",
        locations=["input", "output"], strengths=[.5, 1.], relative_ridge=1e-4,
        coefficients="dense fitted intertwiners; identity-row group weight sharing checked for M and U",
        source_training=False, test_evaluated=False, check_only=check_only,
    ))
    write_json(output / "official_graph_audit.json", audit_resnet_transport(transport_conv, transport_norm))
    rows, comparisons = [], []
    for location in ("input", "output"):
        old_dir = reference / location
        destination = output / location
        run(config, source, destination, root, device, check_only,
            location, old_dir, regular_only=True, replicate=replicate)
        current = json.loads((destination / "results.json").read_text())
        mixed = json.loads((old_dir / "results.json").read_text())
        rows.extend(dict(row, artifact_directory=str(destination.resolve())) for row in current)
        # Cached full-validation rows are used only in full comparisons, not tiny gates.
        if not check_only:
            rows.extend(dict(row, representation_family="mixed", artifact_directory=str(old_dir.resolve())) for row in mixed
                        if row["method"] in METHODS[1:])
            for method in METHODS[1:]:
                for blocks in (0, 1):
                    a = next(r for r in mixed if r["method"] == method and r["shared_blocks"] == blocks)
                    b = next(r for r in current if r["method"] == method and r["shared_blocks"] == blocks)
                    if a["inference_flops"] != b["inference_flops"]:
                        raise AssertionError("Representation comparison changed convolution shapes/FLOPs")
                    comparisons.append(dict(location=location, shared_blocks=blocks, method=method,
                                            mixed=a, regular=b,
                                            task_mean_delta_pp=100*(b["mean_task_accuracy"]-a["mean_task_accuracy"])))
        statistics = torch.load(destination / "activation_statistics.pt", weights_only=True)
        old_statistics = torch.load(old_dir / "activation_statistics.pt", weights_only=True)
        for a, b in zip(statistics, old_statistics):
            if a["count"] != b["count"]:
                raise AssertionError("Cached observation count changed")
            for key in ("sum", "product"):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        maps = load_orbit_maps(destination / "maps.pt")
        for method in METHODS[1:]:
            for mapping in maps[method]:
                audit = regular_map_audit(ZipMap(mapping["merge"], mapping["unmerge"], mapping["metadata"]))
                if audit["output_fields"] != config["architecture"]["fields"][0]:
                    raise AssertionError("Regular output field count differs from original source")
    write_json(output / "results.json", rows)
    write_json(output / "comparison.json", comparisons)
    write_json(output / "complete.json", dict(
        rows=len(rows), check_only=check_only, all_passed=True, test_evaluated=False,
        output_representation="same canonical regular action as each source",
        cached_statistics_bitwise_identical=True,
        scalar_and_source_controls_reproduced=not check_only,
    ))
    lines = ["# Preserve regular representations with fitted equivariant maps", "",
             "Six C4 regular output fields (24 coordinates) at both shared interfaces; both sources have the same representation.",
             "Matching locations, activation moments, source checkpoints, widths and ridge/strengths are frozen.",
             "Dense fits retain arbitrary real regular-intertwiner coefficients, audited by identity-row weight sharing.",
             "", "| Location | Shared blocks | Method | Mixed mean | Regular mean | Delta pp | Mixed joint | Regular joint |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in comparisons:
        a,b=row["mixed"],row["regular"]
        lines.append(f"| {row['location']} | {row['shared_blocks']} | {row['method']} | {a['mean_task_accuracy']:.2%} | {b['mean_task_accuracy']:.2%} | {row['task_mean_delta_pp']:+.2f} | {a['joint_accuracy']:.2%} | {b['joint_accuracy']:.2%} |")
    lines += ["", "Equal means initialize whole-field assignments; half/full fits can mix fields and multiple group phases while retaining exactly the regular action.",
              "No source training or nonlinear coordinate reparameterization is claimed. Boundary decoders and skip matrices remain explicit.",
              "Tiny integration accuracies are not estimates." if check_only else "One source pair per dataset, development validation only. Scalar/source controls reproduce cached predictions.", ""]
    (output / "report.md").write_text("\n".join(lines))


def pair_study(config, source, output, root, device, replicate):
    """Repeat the frozen pilot comparison for one independently trained pair."""
    if output.exists():
        raise FileExistsError(output)
    if replicate not in config["training"]["seeds"]:
        raise ValueError("Replicate must be in the frozen source config")
    output.mkdir(parents=True)
    write_json(output / "protocol.json", dict(
        config=config, replicate=replicate,
        model_seeds=dict(a=replicate, b=10000 + replicate),
        locations=["input", "output"], shared_blocks=[0, 1],
        primary_representation="six canonical regular C4 fields at both interfaces",
        mixed_representation="paired ablation with identical source statistics",
        source_training=False, test_evaluated=False,
    ))
    # Preserve the pilot's sequence: freeze input/hidden maps, compare sites,
    # then compare regular and mixed representations on the exact same moments.
    run(config, source, output / "mixed-input", root, device, replicate=replicate)
    compare_locations(config, source, output / "locations", root, device,
                      output / "mixed-input", replicate=replicate)
    compare_representations(config, source, output / "regular", root, device,
                            output / "locations", replicate=replicate)
    complete = json.loads((output / "regular/complete.json").read_text())
    if not complete["all_passed"] or complete["check_only"]:
        raise AssertionError("Pair comparison failed its full-run gates")
    rows = json.loads((output / "regular/results.json").read_text())
    write_json(output / "results.json", [dict(row, replicate=replicate) for row in rows])
    (output / "report.md").write_text((output / "regular/report.md").read_text())
    write_json(output / "complete.json", dict(complete, replicate=replicate))


def depth_study(config, source, output, root, device, reference, replicate=0, check_only=False):
    """Add the complete first stage to the frozen stem/one-block depth curve."""
    torch.set_num_threads(config["training"]["threads"])
    if output.exists():
        raise FileExistsError(output)
    previous = json.loads((reference / "complete.json").read_text())
    if not previous["all_passed"] or previous["check_only"] or previous["rows"] != 32:
        raise ValueError("Depth study requires the completed regular/mixed pair reference")
    output.mkdir(parents=True)
    write_json(output / "protocol.json", dict(
        config=config, replicate=replicate, reference=str(reference.resolve()),
        shared_blocks=[0, 1, 2], new_boundary=2,
        locations=["input", "output"],
        stream_tying="one map at stem and both identity residual sums",
        branch_maps="one independent hidden map per shared block",
        output_matching="blocks.2.relu1, after stage 1 and before first retained projection",
        regular_representation="six canonical C4 regular fields at all three interfaces",
        source_training=False, test_evaluated=False, check_only=check_only,
    ))
    graph_audit = audit_resnet_transport(transport_conv, transport_norm)
    write_json(output / "official_graph_audit.json", graph_audit)
    if not graph_audit["all_passed"]:
        raise AssertionError("Official residual graph audit failed")
    rows, controls = [], {}
    for location in ("input", "output"):
        mixed = output / f"mixed-{location}"
        regular = output / f"regular-{location}"
        run(config, source, mixed, root, device, check_only, location,
            None if location == "input" else output / "mixed-input",
            replicate=replicate, max_blocks=2, boundaries=(2,))
        run(config, source, regular, root, device, check_only, location, mixed,
            regular_only=True, replicate=replicate, max_blocks=2, boundaries=(2,))
        for path, family in ((mixed, "mixed"), (regular, "regular")):
            values = json.loads((path / "results.json").read_text())
            rows.extend(dict(r, replicate=replicate, artifact_directory=str(path.resolve()))
                        for r in values if family == "mixed" or r["method"] in METHODS[1:])
            protocol = json.loads((path / "protocol.json").read_text())
            old_protocol = json.loads((reference / location / "protocol.json").read_text())
            for key in ("config", "sources", "calibration_indices"):
                if protocol[key] != old_protocol[key]:
                    raise AssertionError(f"Depth curve changed {key}")
            stats = torch.load(path / "activation_statistics.pt", weights_only=True)
            current_maps = load_orbit_maps(path / "maps.pt")
            if location == "output":
                before = output / f"{family}-input"
                old_stats = torch.load(before / "activation_statistics.pt", weights_only=True)
                old_maps = load_orbit_maps(before / "maps.pt")
                for index in (1, 2):
                    if stats[index]["count"] != old_stats[index]["count"]:
                        raise AssertionError("Hidden observation counts changed between matching sites")
                    for key in ("sum", "product"):
                        torch.testing.assert_close(stats[index][key], old_stats[index][key], atol=0, rtol=0)
                    for method in METHODS:
                        for key in ("merge", "unmerge"):
                            torch.testing.assert_close(current_maps[method][index][key],
                                                       old_maps[method][index][key], atol=0, rtol=0)
                controls[f"{family}_both_hidden_maps_and_statistics_fixed"] = True
            elif not check_only:
                old_stats = torch.load(reference / "input/activation_statistics.pt", weights_only=True)
                old_map_directory = (reference / "input" if family == "regular"
                                     else Path(old_protocol["reference"]))
                old_maps = load_orbit_maps(old_map_directory / "maps.pt")
                # First two interfaces are exactly the old input/first-hidden sites.
                for index in (0, 1):
                    if stats[index]["count"] != old_stats[index]["count"]:
                        raise AssertionError("Previous input observation counts changed")
                    for key in ("sum", "product"):
                        torch.testing.assert_close(stats[index][key], old_stats[index][key], atol=0, rtol=0)
                    for method in METHODS:
                        for key in ("merge", "unmerge"):
                            torch.testing.assert_close(current_maps[method][index][key],
                                                       old_maps[method][index][key], atol=0, rtol=0)
                controls[f"{family}_previous_input_interfaces_reproduced"] = True
            if not check_only:
                old_rows = {r["label"]: r for r in json.loads((reference / location / "results.json").read_text())}
                for row in (r for r in values if r["method"] in ("unmerged", "unmerged_bn_reset")):
                    for key in ("task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "joint_accuracy"):
                        if abs(row[key] - old_rows[row["label"]][key]) > 1e-8:
                            raise AssertionError(f"Depth curve source metric changed: {row['label']}/{key}")
                    a = torch.load(path / f"{row['label']}_predictions.pt", weights_only=True)
                    b = torch.load(reference / location / f"{row['label']}_predictions.pt", weights_only=True)
                    torch.testing.assert_close(a["logits"], b["logits"], atol=3e-5, rtol=3e-4)
                    torch.testing.assert_close(a["labels"], b["labels"], atol=0, rtol=0)
                controls[f"{family}_{location}_source_predictions_reproduced"] = True
    write_json(output / "depth2_results.json", rows)
    if not check_only:
        old_rows = json.loads((reference / "results.json").read_text())
        # Source controls already occur in the frozen rows; avoid duplicate group entries.
        rows = [dict(r, replicate=replicate, reused_previous_depth=True) for r in old_rows] + [
            r for r in rows if r["shared_blocks"] == 2]
    write_json(output / "results.json", rows)
    write_json(output / "checks.json", controls)
    write_json(output / "complete.json", dict(
        rows=len(rows), check_only=check_only, all_passed=True,
        new_boundary=2, source_training=False, test_evaluated=False,
        prior_depths_reused=not check_only,
    ))
    lines = ["# Residual depth curve through the complete first stage", "",
             "Stem plus zero, one or two identity blocks; four source-tail blocks remain at depth two.",
             "Six regular C4 fields at all structured regular interfaces; mixed actions remain an ablation.",
             "Depths zero/one are cached, depth two is newly evaluated on the same sources and validation split.",
             "Tiny integration scores are not estimates." if check_only else "Full 5,000-example validation union; four C4 actions; no source training.", "",
             "| Location | Blocks | Family | Method | Task A | Task B | Task mean | Joint |", "|---|---:|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['stream_matching_location']} | {r['shared_blocks']} | {r['representation_family']} | {r['method']} | {r['task_a_accuracy']:.2%} | {r['task_b_accuracy']:.2%} | {r['mean_task_accuracy']:.2%} | {r['joint_accuracy']:.2%} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")


def full_study(config, source, output, root, device, reference, replicate=0, check_only=False):
    """All six blocks, both projections and final normalization shared once."""
    if output.exists():
        raise FileExistsError(output)
    previous = json.loads((reference / "complete.json").read_text())
    if not previous["all_passed"] or previous["check_only"] or previous["rows"] != 46:
        raise ValueError("Full merge requires the completed first-stage depth reference")
    output.mkdir(parents=True)
    torch.set_num_threads(config["training"]["threads"])
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, sources, cal, val, indices, source_records = inputs(config, source, root, device, replicate)
    images = next(iter(cal))[0][:config["merging"]["probe_examples"]].to(device)
    checks = backbone_checks(native, sources, images)
    audit = audit_resnet_transport(transport_conv, transport_norm)
    if not audit["all_passed"]:
        raise AssertionError("Official graph transport audit failed")
    write_json(output / "official_graph_audit.json", audit)
    write_json(output / "protocol.json", dict(
        config=config, replicate=replicate, sources=source_records, calibration_indices=indices,
        reference=str(reference.resolve()), source_training=False, test_evaluated=False, check_only=check_only,
        map_order=["stream1", "stream2", "stream3"]+[f"hidden{i+1}" for i in range(6)],
        stream_sites=dict(input=["blocks.0.relu1", "blocks.3.relu1", "blocks.5.relu1"],
                          output=["blocks.2.relu1", "blocks.4.relu1", "final_relu"]),
        hidden_sites=[f"blocks.{i}.relu2" for i in range(6)],
        representation="canonical regular fields 6/12/24 per stage; mixed action ablation",
        projections="M_out W_skip U_in on the preactivated input; identity skips use literal M U",
        readout="one final BN/ReLU and spatial mean; each task head W_source P_source U_source is precomputed",
        retained_source_backbones=False, retained_task_specific_nonlinear_layers=False,
        implementation_sha256={str(p.relative_to(ROOT)): checkpoint_sha256(p) for p in
                               (Path(__file__).resolve(), ROOT/"common/reconstruction.py", ROOT/"common/zipit_reference.py")},
    ))
    write_json(output/"checks.json",checks)
    cached_source = reference / "mixed-output"
    if not check_only:
        maps = backbone_control_maps(sources[0], True)
        actions = [quotient_actions(m.unmerge,"C4") for m in maps]
        widened = ResidualBackboneMerge(sources,maps,actions).to(device).eval()
        _, predictions = study.evaluate(widened,val,device)
        old = torch.load(cached_source/"unmerged_predictions.pt",weights_only=True)
        torch.testing.assert_close(predictions["labels"],old["labels"],atol=0,rtol=0)
        torch.testing.assert_close(predictions["logits"],old["logits"],atol=6e-5,rtol=5e-4)
        checks["full_validation_uncompressed_max_logit_error"] = float((predictions["logits"]-old["logits"]).abs().max())
        checks["full_validation_uncompressed_passed"] = True
        torch.save(predictions,output/"uncompressed_predictions.pt")
        write_json(output/"checks.json",checks)
        del widened
    rows, counts = [], []
    for location in ("input","output"):
        count = min(128,config["merging"]["calibration_examples"]) if check_only else config["merging"]["calibration_examples"]
        records = collect_backbone_statistics(sources,cal,device,count,config["merging"]["samples_per_batch"],location)
        destination = output/location
        destination.mkdir()
        torch.save(records,destination/"activation_statistics.pt")
        # Only stream sites change. Prove all hidden moments identical before
        # reusing their completed matching and duplicate-recovery computations.
        if location=="output":
            old_records=torch.load(output/"input/activation_statistics.pt",weights_only=True)
            for a,b in zip(records[3:],old_records[3:]):
                if a["count"]!=b["count"]:raise AssertionError("Hidden counts changed")
                for key in ("sum","product"):
                    torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
        audit_records=records if location=="input" else records[:3]
        duplicates = study.automatic_duplicate_audit(audit_records,config["merging"]["alpha"],[config["merging"]["beta"]])
        if location=="output":
            prior_duplicates=json.loads((output/"input/duplicate_checks.json").read_text())
            duplicates += [r for r in prior_duplicates["official"] if r["layer"]>3]
        if not all(r["recovery_passed"] for r in duplicates):
            write_json(destination/"duplicate_checks.json",dict(official=duplicates))
            raise AssertionError("Automatic official full-backbone duplicate recovery failed")
        regular_duplicates = study.automatic_duplicate_audit(
            audit_records,config["merging"]["alpha"],[config["merging"]["beta"]],
            matching=lambda corr,width: canonical_regular_map(orbit_ward(corr,width,regular_only=True)))
        if location=="output":
            regular_duplicates += [r for r in prior_duplicates["regular"] if r["layer"]>3]
        write_json(destination/"duplicate_checks.json",dict(official=duplicates,regular=regular_duplicates,
                                                           hidden_checks_reused_after_exact_moment_verification=location=="output"))
        if not all(r["recovery_passed"] for r in regular_duplicates):
            raise AssertionError("Automatic regular full-backbone duplicate recovery failed")
        for family in ("mixed","regular"):
            variants, actions = make_maps(records if location=="input" else records[:3],
                                         config["merging"],regular_only=family=="regular")
            if location=="output":
                frozen=load_orbit_maps(output/"input"/family/"maps.pt")
                for method in METHODS:
                    variants[method] += [ZipMap(m["merge"],m["unmerge"],m["metadata"]) for m in frozen[method][3:]]
                actions += [quotient_actions(m["unmerge"],"C4") for m in frozen["equal_mean"][3:]]
            path = destination/family
            path.mkdir()
            saved = {name:[dict(merge=m.merge,unmerge=m.unmerge,metadata=m.metadata) for m in maps]
                     for name,maps in variants.items()}
            torch.save(saved,path/"maps.pt")
            write_json(path/"actions.json",[a.tolist() for a in actions])
            if family=="regular":
                write_json(path/"map_checks.json",{method:[regular_map_audit(m) for m in maps]
                                                  for method,maps in variants.items() if method!="official_scalar"})
            old_protocol=json.loads((reference/f"{family}-{location}"/"protocol.json").read_text())
            if old_protocol["config"]!=config or old_protocol["sources"]!=source_records or old_protocol["calibration_indices"]!=indices:
                raise AssertionError("Full merge changed source recipe/checkpoints/calibration")
            if not check_only:
                old_records=torch.load(reference/f"{family}-{location}"/"activation_statistics.pt",weights_only=True)
                old_maps=load_orbit_maps(reference/f"{family}-{location}"/"maps.pt")
                for current,old_index in ((0,0),(3,1),(4,2)):
                    if records[current]["count"]!=old_records[old_index]["count"]:
                        raise AssertionError("First-stage observation counts changed")
                    for key in ("sum","product"):
                        torch.testing.assert_close(records[current][key],old_records[old_index][key],atol=0,rtol=0)
                    for method in METHODS:
                        for key in ("merge","unmerge"):
                            torch.testing.assert_close(saved[method][current][key],old_maps[method][old_index][key],atol=0,rtol=0)
                checks[f"{family}_{location}_first_stage_maps_and_statistics_reproduced"]=True
            if location=="output":
                before=load_orbit_maps(output/"input"/family/"maps.pt")
                for method in METHODS:
                    for i in range(3,9):
                        for key in ("merge","unmerge"):
                            torch.testing.assert_close(saved[method][i][key],before[method][i][key],atol=0,rtol=0)
                checks[f"{family}_all_six_hidden_maps_fixed"]=True
            for method in METHODS if family=="mixed" else METHODS[1:]:
                maps=variants[method]
                assigned=None if method=="official_scalar" else actions
                norm=variants["equal_mean"] if method.startswith("fit_") else None
                def build():
                    return ResidualBackboneMerge(sources,maps,assigned,norm).to(device)
                model=build()
                seen=recalibrate_batch_norm(model,cal,device,min(128,config["merging"]["recalibration_examples"]) if check_only else config["merging"]["recalibration_examples"])
                model.eval()
                checkpoint=path/f"{method}_block6.pt"
                save_checkpoint(checkpoint,model,dict(method=method,family=family,shared_blocks=6,config=config))
                restored=build()
                restored.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["state_dict"],strict=True)
                restored.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(restored(images),model(images),atol=3e-5,rtol=3e-4)
                    hidden=backbone_equivariance(restored,images)
                head_error=None
                if assigned is not None:
                    head_error=max(float((head.weight.detach()@action.to(head.weight)-head.weight.detach()).abs().max())
                                   for head in restored.heads for action in assigned[2])
                    if hidden["relative_rms"]>2e-5 or head_error>2e-6:
                        raise AssertionError("Full-backbone/head equivariance failed")
                loader=make_loader(Subset(val.dataset,range(32)),config["training"],device,0) if check_only else val
                metrics,predictions=study.evaluate(restored,loader,device)
                if assigned is not None and metrics["mean_invariance_error"]>1e-8:
                    raise AssertionError("Full merge output invariance failed")
                row=dict(label=f"{method}_block6",method=method,replicate=replicate,
                         representation_family="scalar" if assigned is None else family,
                         stream_matching_location=location,shared_blocks=6,shared_convolutions=15,
                         retained_source_prefixes=False,retained_source_backbones=False,
                         retained_task_specific_nonlinear_layers=False,strict_reload_passed=True,
                         bn_reset_examples=seen,hidden_equivariance=hidden,head_intertwiner_max_error=head_error,
                         artifact_directory=str(path.resolve()),**metrics,**study.resources(restored))
                if not check_only:
                    with torch.inference_mode():row["inference_flops"]=inference_flops(restored,images[:1])
                    row["fixed_map_coefficients"]=sum(m.matrix.numel() for m in restored.modules() if isinstance(m,ChannelMap))
                    torch.save(predictions,path/f"{method}_block6_predictions.pt")
                rows.append(row)
                write_json(output/"full_results.json",rows)
                print(f"{location}/{family}/{method}: mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%} inv={metrics['mean_invariance_error']:.2e}",flush=True)
        counts.append(records)
    for a,b in zip(counts[0][3:],counts[1][3:]):
        if a["count"]!=b["count"]:raise AssertionError("Hidden counts changed")
        for key in ("sum","product"):torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    checks["all_six_hidden_statistics_fixed"]=True
    write_json(output/"checks.json",checks)
    write_json(output/"full_results.json",rows)
    if not check_only:
        old_rows=json.loads((reference/"results.json").read_text())
        rows=[dict(r,replicate=replicate,reused_previous_depth=True) for r in old_rows]+rows
    write_json(output/"results.json",rows)
    write_json(output/"complete.json",dict(rows=len(rows),check_only=check_only,all_passed=True,
                                         new_boundary=6,source_training=False,test_evaluated=False,
                                         one_shared_backbone=True,retained_task_specific_nonlinear_layers=False))
    lines=["# Fully shared residual backbone","","One stem, six blocks, both projections, one final BN/ReLU and spatial pool; two linear task readouts.",
           "No task-specific nonlinear suffix or runtime decoder. Regular stage widths retain 6/12/24 canonical C4 fields.",
           "Tiny integration scores are execution checks only." if check_only else "Five-thousand-example validation union; all four C4 actions; no source training.","",
           "| Location | Family | Method | Task A | Task B | Task mean | Joint |","|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["shared_blocks"]==6:
            lines.append(f"| {r['stream_matching_location']} | {r['representation_family']} | {r['method']} | {r['task_a_accuracy']:.2%} | {r['task_b_accuracy']:.2%} | {r['mean_task_accuracy']:.2%} | {r['joint_accuracy']:.2%} |")
    (output/"report.md").write_text("\n".join(lines)+"\n")


BENCHMARK_METHODS = ("official_scalar", "scalar_fit_full", "regular_equal", "regular_full")
MATCHED_METHODS = ("official_scalar", "scalar_fit_full", "ward_fit_full", "regular_full")
BENCHMARK_NAMES = {"model_a": "Model A", "model_b": "Model B", "official_scalar": "ZipIt",
                   "scalar_fit_full": "ZipIt + reconstruction fit", "regular_full": "Equivariant ZipIt",
                   "ward_fit_full": "Unconstrained Ward + reconstruction fit",
                   "regular_equal": "Equivariant equal mean (ablation)"}


def partition_duplicate_status(fixtures,method,used_layers=None):
    """Record mean/copy self-recovery; it is not a theorem for greedy fitting."""
    family={"official_scalar":"official","scalar_fit_full":"official",
            "ward_fit_full":"scalar_ward","regular_full":"regular","regular_equal":"regular"}[method]
    selected=[row for row in fixtures[family] if used_layers is None or row['layer'] in used_layers]
    return dict(mean_copy_recovery_passed=all(r['recovery_passed'] for r in selected),
        failed_fixtures=sum(not r['recovery_passed'] for r in selected),fixtures=len(selected),
        scope="initial partition mean/copy maps on automatic duplicate activations; fitted decoder recovery is not measured")


def benchmark_maps(records, settings, matched=False, group_name="C4"):
    """One official partition and one canonical regular partition, with paired fits."""
    variants, actions = make_maps(records, settings, regular_only=True, group_name=group_name)
    result = dict(official_scalar=variants["official_scalar"],
                scalar_fit_full=fit_scalar_maps(records, variants["official_scalar"], settings["relative_ridge"], group_name=group_name),
                regular_equal=variants["equal_mean"], regular_full=variants["fit_full"])
    if matched:
        result["ward_equal"] = [scalar_ward(study.similarities(r, group_name)[0], len(r["sum"])//2) for r in records]
        result["ward_fit_full"] = fit_scalar_maps(records, result["ward_equal"], settings["relative_ridge"],
                                                  partition_name="unconstrained scalar Ward", group_name=group_name)
    return result, actions


def benchmark_model(sources, variants, method, blocks, actions):
    structured = method.startswith("regular_")
    norm = variants["regular_equal"] if structured else variants[
        "ward_equal" if method == "ward_fit_full" else "official_scalar"]
    if blocks == 6:
        return ResidualBackboneMerge(sources, variants[method], actions if structured else None, norm)
    if blocks in (3,4,5):
        return ResidualStagePrefixMerge(sources,variants[method],blocks,actions if structured else None,norm)
    return ResidualPrefixMerge(sources, variants[method], blocks, actions if structured else None, norm)


def benchmark_study(config, source, output, root, device, replicate=0, check_only=False,
                    evaluation_split="validation", reference=None, matched=False, all_depths=False):
    """Standalone matched comparison; optional all-depth prototype/wide cohort."""
    if evaluation_split not in ("validation", "test"):
        raise ValueError("Expected validation or test evaluation")
    if evaluation_split == "test" and (reference is None or check_only):
        raise ValueError("Test evaluation requires a completed validation reference and full evaluation")
    if output.exists():
        raise FileExistsError(output)
    if matched and evaluation_split != "validation":
        raise ValueError("Matched ablation currently uses validation only; test stays reserved")
    methods = MATCHED_METHODS if matched else BENCHMARK_METHODS
    depths=(1,2,3,4,5,6) if all_depths else (1,2,6)
    prototype="readout" in config["architecture"]
    if all_depths and not matched:
        raise ValueError("All-depth variant comparison requires matched methods")
    torch.set_num_threads(config["training"]["threads"])
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, sources, cal, validation, indices, source_records = inputs(config, source, root, device, replicate)
    output.mkdir(parents=True)
    images = next(iter(cal))[0][:config["merging"]["probe_examples"]].to(device)
    checks = backbone_checks(native, sources, images)
    checks["partial_transport"] = structural_checks(native, sources, images, max_blocks=2)
    if all_depths:
        checks["middle_transport"]=stage_prefix_checks(sources,images)
    graph_audit = audit_resnet_transport(transport_conv, transport_norm)
    if not graph_audit["all_passed"]:
        raise AssertionError("Official graph transport audit failed")
    write_json(output / "official_graph_audit.json", graph_audit)
    if evaluation_split == "test":
        previous = json.loads((reference / "protocol.json").read_text())
        complete = json.loads((reference / "complete.json").read_text())
        if (not complete["all_passed"] or complete["check_only"] or previous["evaluation_split"] != "validation"
                or previous["config"] != config or previous["sources"] != source_records
                or previous["calibration_indices"] != indices or previous["replicate"] != replicate):
            raise ValueError("Test reference differs from the frozen validation experiment")
        from experiments.planar.data import test_data
        loader = make_loader(test_data(root, dataset=config["training"]["dataset"]),
                             config["training"], device, config["training"]["split_seed"])
    else:
        loader = (make_loader(Subset(validation.dataset, range(min(32, len(validation.dataset)))),
                              config["training"], device, 0) if check_only else validation)
    protocol = dict(config=config, replicate=replicate, sources=source_records, calibration_indices=indices,
                    evaluation_split=evaluation_split, test_evaluated=evaluation_split == "test", check_only=check_only,
                    shared_blocks=list(depths), stream_matching_location="output", methods=list(methods),
                    prototype_readout=prototype,
                    automatic_duplicate_policy="report failed initial-partition diagnostics without changing the matcher; exact-copy/export/transport gates remain strict" if all_depths else "legacy automatic-recovery gate",
                    output_policy="partial: two 512D source heads scored on their task subsets; full: one equally averaged transported 512D head, then normalize and score all prototypes" if prototype else "two original task heads",
                    joint_score_policy="single prototype head/source: raw shared cosine scores; multihead partials: per-task softmax +2" if prototype else "per-task softmax +2",
                    study="matched fitted matchers v1" if matched else "original residual benchmark",
                    normalization_conditions=["baseline", "transported_full_downstream"] if matched else ["baseline"],
                    normalization_condition_depths={"baseline": list(depths), "transported_full_downstream": [6]} if matched else None,
                    primary_equivariant="regular_full", source_training=False, head_refitting=False,
                    scalar_fit="frozen official clusters; exact mean anchor; same symmetrized raw Q, ridge and strength=1 as EqZipIt",
                    normalization="partition mean affine initialization and identical training-only BN reset; regular actions use orbit-tied BN, scalar variants independent BN",
                    matched_comparison_caveat="Ward objective and fit matched; equivariant proposals impose group closure, canonical regular output, and orbit-tied normalization" if matched else None,
                    matching_labels_used=False, reference=str(reference.resolve()) if reference is not None else None,
                    implementation_sha256={str(p.relative_to(ROOT)): checkpoint_sha256(p) for p in (
                        Path(__file__).resolve(), ROOT / "common/reconstruction.py", ROOT / "common/zipit_reference.py",
                        ROOT / "experiments/planar/orbit_merging.py", ROOT / "experiments/planar/data.py",
                        ROOT / "experiments/planar/residual.py", ROOT / "experiments/planar/task_study.py")})
    write_json(output / "protocol.json", protocol)
    rows = []
    for index, task in enumerate(("a", "b")):
        model = (PrototypeSourceReadout(sources[index]) if prototype else study.TaskSource(sources[index],task)).to(device).eval()
        supported=("a","b") if prototype else (task,)
        metrics, predictions = study.evaluate(model, loader, device, supported=supported)
        if prototype:
            cached=Path(source_records[index]["checkpoint"]).parent/"all_tasks_validation_predictions.pt"
            if cached.exists():
                before=torch.load(cached,weights_only=True)
                n=len(predictions["labels"])
                torch.testing.assert_close(predictions["labels"],before["labels"][:n],atol=0,rtol=0)
                torch.testing.assert_close(predictions["logits"],before["logits"][:n],atol=6e-5,rtol=5e-4)
                checks[f"prototype_source_{task}_cached_predictions_reproduced"]=True
        row = dict(label=f"model_{task}", method=f"model_{task}", replicate=replicate, shared_blocks=None,
                   supported_tasks=list(supported), missing_task=None if prototype else "head absent; zero by label coverage",
                   training_classes=list(study.TASKS[task]),
                   bn_reset_examples=0, **metrics, **study.resources(model),
                   inference_flops=inference_flops(model, images[:1]))
        rows.append(row)
        torch.save(predictions, output / f"model_{task}_predictions.pt")
    source_pair = study.SourcePair(sources).to(device).eval()
    source_metrics, source_predictions = study.evaluate(source_pair, loader, device)
    torch.save(source_predictions, output / "unmerged_predictions.pt")
    write_json(output / "unmerged_metrics.json", source_metrics)
    maps = backbone_control_maps(sources[0], True)
    widened = ResidualBackboneMerge(sources, maps, [quotient_actions(m.unmerge, "C4") for m in maps]).to(device).eval()
    _, widened_predictions = study.evaluate(widened, loader, device)
    reference_predictions=source_predictions
    if prototype:
        # Source-function recovery with separate nonlinear readouts, followed
        # by an explicitly distinct output-only averaging reference.
        separate=ResidualStagePrefixMerge(sources,maps,6,[quotient_actions(m.unmerge,"C4") for m in maps]).to(device).eval()
        _,separate_predictions=study.evaluate(separate,loader,device)
        torch.testing.assert_close(separate_predictions["logits"],source_predictions["logits"],atol=6e-5,rtol=5e-4)
        checks["uncompressed_separate_source_functions_passed"]=True
        reference_metrics,reference_predictions=study.evaluate(PrototypeEmbeddingReference(sources).to(device).eval(),loader,device)
        write_json(output/"unmerged_shared_embedding_metrics.json",reference_metrics)
        torch.save(reference_predictions,output/"unmerged_shared_embedding_predictions.pt")
        del separate
    torch.testing.assert_close(widened_predictions["logits"], reference_predictions["logits"], atol=6e-5, rtol=5e-4)
    checks["evaluation_uncompressed_max_logit_error"] = float(
        (widened_predictions["logits"] - reference_predictions["logits"]).abs().max())
    checks["evaluation_uncompressed_passed"] = True
    del widened
    count = min(128, config["merging"]["calibration_examples"]) if check_only else config["merging"]["calibration_examples"]
    if evaluation_split == "validation":
        full_records = collect_backbone_statistics(sources, cal, device, count, config["merging"]["samples_per_batch"], "output")
        first_records = collect_statistics(sources, cal, device, count, config["merging"]["samples_per_batch"], "output", 1)
        for key in ("sum", "product", "count"):
            torch.testing.assert_close(first_records[1][key], full_records[3][key], atol=0, rtol=0)
        full_variants, full_actions = benchmark_maps(full_records, config["merging"], matched)
        first_variants, first_actions = benchmark_maps(first_records[:1], config["merging"], matched)
    duplicate_cache={}
    for blocks in depths:
        destination = output / f"block{blocks}"
        destination.mkdir()
        if evaluation_split == "test":
            records = torch.load(reference / f"block{blocks}/activation_statistics.pt", weights_only=True)
            saved = load_orbit_maps(reference / f"block{blocks}/maps.pt")
            variants = {method: [ZipMap(m["merge"], m["unmerge"], m["metadata"]) for m in saved[method]]
                        for method in BENCHMARK_METHODS}
            actions = [quotient_actions(m.unmerge, "C4") for m in variants["regular_equal"]]
        elif blocks in (3,4,5,6):
            records, variants, actions = full_records, full_variants, full_actions
        elif blocks == 2:
            select = (0, 3, 4)
            records = [full_records[i] for i in select]
            variants = {method: [sequence[i] for i in select] for method, sequence in full_variants.items()}
            actions = [full_actions[i] for i in select]
        else:
            records = first_records
            variants = {method: sequence + [full_variants[method][3]] for method, sequence in first_variants.items()}
            actions = first_actions + [full_actions[3]]
        torch.save(records, destination / "activation_statistics.pt")
        torch.save({method: [dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata) for m in maps]
                    for method, maps in variants.items()}, destination / "maps.pt")
        regular_checks = {method: [regular_map_audit(m) for m in variants[method]]
                          for method in ("regular_equal", "regular_full")}
        write_json(destination / "map_checks.json", regular_checks)
        if evaluation_split == "validation":
            duplicate_key="full" if blocks in (3,4,5,6) else str(blocks)
            if duplicate_key not in duplicate_cache:
                duplicates = dict(
                    official=study.automatic_duplicate_audit(records, config["merging"]["alpha"], [config["merging"]["beta"]]),
                    regular=study.automatic_duplicate_audit(records, config["merging"]["alpha"], [config["merging"]["beta"]],
                        matching=lambda corr, width: canonical_regular_map(orbit_ward(corr, width, regular_only=True))))
                if matched:
                    duplicates["scalar_ward"] = study.automatic_duplicate_audit(records, 0, [None], matching=scalar_ward)
                duplicate_cache[duplicate_key]=(blocks,duplicates)
            else:
                original_depth,duplicates=duplicate_cache[duplicate_key]
                write_json(destination/"duplicate_reference.json",dict(reused_from_block=original_depth,
                    reason="identical full-depth activation statistics and matchers; no decisions repeated"))
            write_json(destination / "duplicate_checks.json", duplicates)
            # Automatic lossy greedy recovery is a diagnostic, unlike the
            # exact-copy/oracle transport guarantees. Preserve the legacy
            # study gate; new variant runs report failures without changing
            # the matcher or labeling those fixtures as passed.
            if not all_depths and not all(r["recovery_passed"] for fixtures in duplicates.values() for r in fixtures):
                raise AssertionError("Automatic duplicate recovery failed; inspect duplicate_checks.json")
        for method in methods:
            model = benchmark_model(sources, variants, method, blocks, actions).to(device)
            seen = recalibrate_batch_norm(model, cal, device,
                min(128, config["merging"]["recalibration_examples"]) if check_only else config["merging"]["recalibration_examples"])
            model.eval()
            checkpoint = destination / f"{method}.pt"
            save_checkpoint(checkpoint, model, dict(method=method, shared_blocks=blocks, config=config))
            restored = benchmark_model(sources, variants, method, blocks, actions).to(device)
            restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"], strict=True)
            restored.eval()
            with torch.inference_mode():
                torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
                hidden = (backbone_equivariance if blocks == 6 else hidden_equivariance)(restored, images)
            metrics, predictions = study.evaluate(restored, loader, device)
            structured = method.startswith("regular_")
            head_error = None
            if structured and blocks == 6:
                head_error = max(float((head.weight.detach() @ action.to(head.weight) - head.weight.detach()).abs().max())
                                 for head in restored.heads for action in actions[2])
                if head_error > 2e-6:
                    raise AssertionError("Full benchmark head intertwiner check failed")
            if structured and (hidden["relative_rms"] > 2e-5 or metrics["mean_invariance_error"] > 1e-8):
                raise AssertionError("Equivariant benchmark symmetry check failed")
            if blocks == 6 and (hasattr(restored, "sources") or hasattr(restored, "suffixes")):
                raise AssertionError("Full benchmark retained source backbones")
            row = dict(label=f"{method}_block{blocks}", method=method, replicate=replicate,
                       normalization_condition="baseline",
                       shared_blocks=blocks, stream_matching_location="output",
                       representation_family="regular" if structured else "scalar", equivariance_guaranteed=structured,
                       retained_source_backbones=blocks != 6, strict_reload_passed=True,
                       bn_reset_examples=seen, hidden_equivariance=hidden,
                       head_intertwiner_max_error=head_error,
                       artifact_directory=str(destination.resolve()), **metrics, **study.resources(restored),
                       inference_flops=inference_flops(restored, images[:1]))
            if evaluation_split=="validation":
                used_layers=({i+1 for i in range((blocks-1)//2+1)}|{i+1 for i in range(3,3+blocks)}
                             if blocks in (3,4,5,6) else None)
                row['partition_duplicate_diagnostic']=partition_duplicate_status(duplicates,method,used_layers)
            torch.save(predictions, destination / f"{method}_predictions.pt")
            rows.append(row)
            write_json(output / "results.json", rows)
            print(f"block{blocks}/{method}: mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}", flush=True)
            if matched and blocks == 6:
                # Freeze each calibrated baseline, then apply the SAME one-site
                # affine rule and downstream-moment estimator to every method.
                before = {key: value.clone() for key, value in restored.state_dict().items()}
                assigned = actions[2] if structured else None
                matrix, bias, affine = correct_block6_bn1(restored, sources, variants[method][2],
                                                         "transported_full", assigned)
                calibration = recalibrate_downstream_norms(restored, cal, device,
                    min(128, config["merging"]["recalibration_examples"]) if check_only else config["merging"]["recalibration_examples"])
                for key,value in restored.state_dict().items():
                    allowed = key.startswith("blocks.5.bn1.") or (
                        key.startswith(("blocks.5.bn2.", "final_bn.")) and key.endswith(
                            (".running_mean", ".running_var", ".num_batches_tracked")))
                    if not allowed:
                        torch.testing.assert_close(value, before[key], atol=0, rtol=0)
                checks[f"{method}_correction_only_bn1_and_downstream_moments"] = True
                corrected_dir = destination / "transported_full_downstream"
                corrected_dir.mkdir(exist_ok=True)
                corrected_checkpoint = corrected_dir / f"{method}.pt"
                save_checkpoint(corrected_checkpoint, restored, dict(method=method, shared_blocks=6,
                    normalization_condition="transported_full_downstream", config=config))
                reloaded = benchmark_model(sources, variants, method, 6, actions).to(device)
                reloaded.blocks[5].bn1 = FixedAffineNorm(matrix.to(device), bias.to(device))
                reloaded.load_state_dict(torch.load(corrected_checkpoint,map_location=device,weights_only=True)["state_dict"], strict=True)
                reloaded.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(reloaded(images),restored(images),atol=3e-5,rtol=3e-4)
                    hidden = backbone_equivariance(reloaded, images)
                metrics,predictions = study.evaluate(reloaded,loader,device)
                if structured and (hidden["relative_rms"]>2e-5 or metrics["mean_invariance_error"]>1e-8):
                    raise AssertionError("Matched normalization correction broke equivariance")
                corrected = dict(row, label=f"{method}_block6_corrected",
                    normalization_condition="transported_full_downstream", affine_audit=affine,
                    downstream_calibration=calibration, hidden_equivariance=hidden,
                    artifact_directory=str(corrected_dir.resolve()), **metrics,
                    **study.resources(reloaded), inference_flops=inference_flops(reloaded,images[:1]))
                rows.append(corrected)
                torch.save(predictions,corrected_dir/f"{method}_predictions.pt")
                write_json(output/"results.json",rows)
                print(f"block6/{method}/corrected: mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}",flush=True)
    checks["branch_hidden_maps_fixed_across_depths"] = True
    write_json(output / "checks.json", checks)
    write_json(output / "complete.json", dict(rows=len(rows), all_passed=True, check_only=check_only,
               test_evaluated=evaluation_split == "test", evaluation_split=evaluation_split,
               source_training=False, head_refitting=False, scalar_fit_partition_frozen=True,
               matched_matchers=matched,all_depths=all_depths,
               automatic_partition_recovery_all_passed=all(
                   r.get('partition_duplicate_diagnostic',{}).get('mean_copy_recovery_passed',True) for r in rows)))
    lines = ["# Residual merging benchmark", "", f"Pair {replicate}; {evaluation_split}; all four C4 actions.",
             "Integration scores are execution checks only." if check_only else "Training-only calibration and BN reset; no head refitting.",
             "CLIP source rows measure both tasks; single-head joint uses shared cosine scores, multihead partials per-task softmax." if prototype else "Source missing heads score zero by label coverage (*), not measured transfer.", ""]
    for blocks,condition in [(d,"baseline") for d in depths] + ([(6,"transported_full_downstream")] if matched else []):
        lines += [f"## {blocks} shared residual blocks; {condition}", "", "| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        display_methods = ("model_a", "model_b", "official_scalar", "scalar_fit_full") + (("ward_fit_full",) if matched else ()) + ("regular_full",)
        for method in display_methods:
            r = next(r for r in rows if r["method"] == method and (r["shared_blocks"] is None or
                     (r["shared_blocks"] == blocks and r["normalization_condition"] == condition)))
            a = f"{100*r['task_a_accuracy']:.2f}" + ("*" if not r['tasks']['a']['supported'] else "")
            b = f"{100*r['task_b_accuracy']:.2f}" + ("*" if not r['tasks']['b']['supported'] else "")
            dagger="†" if not r.get('partition_duplicate_diagnostic',{}).get('mean_copy_recovery_passed',True) else ""
            lines.append(f"| {BENCHMARK_NAMES[method]}{dagger} | {r['inference_flops']['total']/1e9:.3f} | {100*r['joint_accuracy']:.2f} | {a} | {b} | {100*r['mean_task_accuracy']:.2f} | {r['mean_invariance_error']:.2e} |")
        lines.append("")
    lines += ["† Initial partition failed at least one mean/copy automatic duplicate diagnostic. Fitted-map recovery is not measured by that fixture. Official code remains unchanged; strict export, exact-copy/oracle, transport and reload gates still apply.",""]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def localize_study(config, source, output, root, device, reference, replicate=0, check_only=False):
    """Freeze completed maps; locate loss at blocks 3/4/5/6 and final BN/ReLU."""
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(config["training"]["threads"])
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    previous = json.loads((reference / "protocol.json").read_text())
    complete = json.loads((reference / "complete.json").read_text())
    if not complete["all_passed"] or complete["check_only"] or previous["evaluation_split"] != "validation":
        raise ValueError("Localization requires a completed validation benchmark")
    _, sources, cal, val, indices, source_records = inputs(config, source, root, device, replicate)
    if (previous["config"] != config or previous["sources"] != source_records
            or previous["calibration_indices"] != indices or previous["replicate"] != replicate):
        raise ValueError("Localization reference has different sources/config/calibration")
    saved = load_orbit_maps(reference / "block6/maps.pt")
    variants = {method: [ZipMap(m["merge"], m["unmerge"], m["metadata"]) for m in saved[method]]
                for method in BENCHMARK_METHODS}
    actions = [quotient_actions(m.unmerge, "C4") for m in variants["regular_equal"]]
    for method in ("regular_equal", "regular_full"):
        for mapping in variants[method]:
            regular_map_audit(mapping)
    earlier = load_orbit_maps(reference / "block2/maps.pt")
    for method in BENCHMARK_METHODS:
        for current, index in enumerate((0, 3, 4)):
            for key in ("merge", "unmerge"):
                torch.testing.assert_close(getattr(variants[method][index], key), earlier[method][current][key], atol=0, rtol=0)
    output.mkdir(parents=True)
    torch.save(saved, output / "frozen_maps.pt")
    images = next(iter(cal))[0][:config["merging"]["probe_examples"]].to(device)
    checks = stage_prefix_checks(sources, images)
    write_json(output / "checks.json", checks)
    write_json(output / "protocol.json", dict(
        config=config, replicate=replicate, sources=source_records, calibration_indices=indices,
        reference=str(reference.resolve()), frozen_maps_sha256=checkpoint_sha256(reference / "block6/maps.pt"),
        shared_blocks=[2, 3, 4, 5, 6], methods=list(BENCHMARK_METHODS), check_only=check_only,
        maps_refitted=False, matching_repeated=False, source_training=False, head_refitting=False, test_evaluated=False,
        normalization="original scalar or regular-equal affine initialization; same training-only BN reset",
        final_readout_control="six shared blocks decoded before each source final BN/ReLU versus cached shared final BN/ReLU",
        component_diagnostics="training-only actual versus source-forced block input versus map-only reconstruction",
        cautions="projection steps also introduce the next frozen stream map; component errors are not causal task-loss attribution",
        implementation_sha256={str(p.relative_to(ROOT)): checkpoint_sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "common/reconstruction.py", ROOT / "merging/planar/zipit.py")},
    ))
    loader = (make_loader(Subset(val.dataset, range(min(32, len(val.dataset)))), config["training"], device, 0)
              if check_only else val)
    old_rows = json.loads((reference / "results.json").read_text())
    rows = [dict(r, reused_reference=True) for r in old_rows if r["shared_blocks"] is None] if not check_only else []
    for blocks in range(2, 7):
        path = output / f"block{blocks}"
        path.mkdir()
        for method in BENCHMARK_METHODS:
            structured = method.startswith("regular_")
            norm = variants["regular_equal"] if structured else variants["official_scalar"]
            def build():
                return ResidualStagePrefixMerge(sources, variants[method], blocks,
                                                 actions if structured else None, norm).to(device)
            model = build()
            seen = recalibrate_batch_norm(model, cal, device,
                min(128, config["merging"]["recalibration_examples"]) if check_only else config["merging"]["recalibration_examples"])
            model.eval()
            prefix_error = None
            if blocks == 6:
                full_state = torch.load(reference / f"block6/{method}.pt", map_location=device, weights_only=True)["state_dict"]
                own = model.state_dict()
                prefix = {key: value for key, value in full_state.items() if key.startswith(("stem.", "blocks."))}
                prefix_error = max(float((own[key].double()-value.double()).abs().max()) for key, value in prefix.items())
                if not check_only:
                    for key, value in prefix.items():
                        torch.testing.assert_close(own[key], value, atol=5e-5, rtol=5e-4)
                # Hold backbone parameters AND running moments exactly fixed in
                # the paired readout comparison. Retained final BNs were reset.
                model.load_state_dict(dict(own, **prefix), strict=True)
                checks[f"{method}_readout_control_prefix_exact"] = True
            checkpoint = path / f"{method}.pt"
            save_checkpoint(checkpoint, model, dict(method=method, shared_blocks=blocks,
                            readout="decoded source final normalization", config=config))
            restored = build()
            restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"], strict=True)
            restored.eval()
            with torch.inference_mode():
                torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
                hidden = hidden_equivariance(restored, images)
            metrics, predictions = study.evaluate(restored, loader, device)
            if structured and (hidden["relative_rms"] > 2e-5 or metrics["mean_invariance_error"] > 1e-8):
                raise AssertionError("Localization equivariance check failed")
            if blocks == 2 and not check_only:
                old = torch.load(reference / f"block2/{method}_predictions.pt", weights_only=True)
                torch.testing.assert_close(predictions["labels"], old["labels"], atol=0, rtol=0)
                torch.testing.assert_close(predictions["logits"], old["logits"], atol=6e-5, rtol=5e-4)
                old_row = next(r for r in old_rows if r["method"] == method and r["shared_blocks"] == 2)
                for key in ("task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "joint_accuracy"):
                    if abs(metrics[key]-old_row[key]) > 1e-8:
                        raise AssertionError("Frozen two-block anchor failed to reproduce")
                checks[f"{method}_two_block_reference_reproduced"] = True
            row = dict(label=f"{method}_block{blocks}_decoded", method=method, shared_blocks=blocks,
                       readout_policy="source_suffix", replicate=replicate, strict_reload_passed=True,
                       retained_source_convolution_blocks=6-blocks, retained_source_final_bn_relu=True,
                       bn_reset_examples=seen, prefix_difference_before_reference_copy=prefix_error,
                       hidden_equivariance=hidden, artifact_directory=str(path.resolve()),
                       **metrics, **study.resources(restored), inference_flops=inference_flops(restored, images[:1]))
            torch.save(predictions, path / f"{method}_predictions.pt")
            rows.append(row)
            write_json(output / "results.json", rows)
            if blocks == 6 and method in ("scalar_fit_full", "regular_full"):
                diagnostic = component_reconstruction(restored, sources, variants[method], cal, device,
                    examples=8 if check_only else min(128, config["merging"]["recalibration_examples"]))
                write_json(path / f"{method}_component_reconstruction.json", diagnostic)
            print(f"block{blocks}/{method}: mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}", flush=True)
    if not check_only:
        rows += [dict(r, readout_policy="shared_final_bn_relu", reused_reference=True)
                 for r in old_rows if r["shared_blocks"] == 6]
    write_json(output / "results.json", rows)
    write_json(output / "checks.json", checks)
    transitions = []
    for method in BENCHMARK_METHODS:
        curve = sorted([r for r in rows if r["method"] == method and r.get("readout_policy") == "source_suffix"],
                       key=lambda r: r["shared_blocks"])
        if not check_only:
            curve += [r for r in rows if r["method"] == method and r.get("readout_policy") == "shared_final_bn_relu"]
        for a, b in zip(curve, curve[1:]):
            transitions.append(dict(method=method, from_blocks=a["shared_blocks"], to_blocks=b["shared_blocks"],
                from_readout=a["readout_policy"], to_readout=b["readout_policy"],
                task_mean_delta_pp=100*(b["mean_task_accuracy"]-a["mean_task_accuracy"]),
                joint_delta_pp=100*(b["joint_accuracy"]-a["joint_accuracy"])))
    write_json(output / "transitions.json", transitions)
    write_json(output / "complete.json", dict(rows=len(rows), all_passed=True, check_only=check_only,
               test_evaluated=False, maps_frozen=True, shared_blocks=[2, 3, 4, 5, 6], final_readout_control=True))
    lines = ["# Frozen-map residual loss localization", "",
             "Same source pair, all nine maps frozen from the completed benchmark; no fitting or matching repeated.",
             "Projection boundaries are blocks 3 and 5; adding them also activates the next frozen stage map.",
             "At six blocks, source final BN/ReLU is compared with the cached shared final BN/ReLU using identical backbone state.",
             "Component diagnostics are training-only representation errors, not a proof of task-loss causality.",
             "Original source rows have no other-task head; their starred zeros indicate absent label coverage.",
             "Tiny integration metrics are not performance estimates." if check_only else "Full development validation; no test evaluation or head refitting.", "",
             "| Blocks | Readout | Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        a = f"{100*row['task_a_accuracy']:.2f}" + ("*" if row["method"] == "model_b" else "")
        b = f"{100*row['task_b_accuracy']:.2f}" + ("*" if row["method"] == "model_a" else "")
        lines.append(f"| {row['shared_blocks']} | {row.get('readout_policy','original')} | {BENCHMARK_NAMES[row['method']]} | {row['inference_flops']['total']/1e9:.3f} | {100*row['joint_accuracy']:.2f} | {a} | {b} | {100*row['mean_task_accuracy']:.2f} | {row['mean_invariance_error']:.2e} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")


NORM_VARIANTS = ("baseline", "transported_diagonal", "transported_full")


@torch.inference_mode()
def recalibrate_downstream_norms(model, loader, device, max_examples):
    """Sequential, pooled evaluation-input moments at block-six BN2/final BN.

    All modules remain in evaluation mode. Each site's moments are estimated
    after the preceding site's update, pooling all images, C4 actions, space
    and (for OrbitBatchNorm) group coordinates. Use unbiased pooled variance,
    as in PyTorch running_var; gamma/beta and all upstream state stay fixed.
    """
    if max_examples < 2:
        raise ValueError("At least two calibration images required")
    model.eval()
    audit = {}
    for name in ("blocks.5.bn2", "final_bn"):
        module = model.get_submodule(name)
        banks = {key: bank for key, bank in module.named_modules()
                 if isinstance(bank, nn.modules.batchnorm._BatchNorm)}
        if not banks:
            raise ValueError(f"No BatchNorm banks at {name}")
        moments = {}
        def capture(key):
            def hook(bank, arguments):
                value = arguments[0].double()
                axes = (0, *range(2, value.ndim))
                total, square = value.sum(axes), value.square().sum(axes)
                count = value.numel() // value.shape[1]
                if key not in moments:
                    moments[key] = [total, square, count, 1]
                else:
                    record = moments[key]
                    record[0] += total
                    record[1] += square
                    record[2] += count
                    record[3] += 1
            return hook
        hooks = [bank.register_forward_pre_hook(capture(key)) for key, bank in banks.items()]
        seen = 0
        try:
            for images, _ in loader:
                if seen == max_examples:
                    break
                images = images[:max_examples-seen].to(device)
                for turn in range(4):
                    model(torch.rot90(images, turn, (-2, -1)))
                seen += len(images)
        finally:
            for hook in hooks:
                hook.remove()
        if seen != max_examples:
            raise ValueError(f"Requested {max_examples} calibration images, found {seen}")
        records = {}
        for key, bank in banks.items():
            total, square, count, calls = moments[key]
            mean = total / count
            variance = ((square-total*mean)/(count-1)).clamp_min(0)
            if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
                raise AssertionError("Nonfinite calibration moments")
            bank.running_mean.copy_(mean.to(bank.running_mean))
            bank.running_var.copy_(variance.to(bank.running_var))
            bank.num_batches_tracked.fill_(calls)
            records[key] = dict(elements_per_channel=count, forward_calls=calls)
        audit[name] = dict(examples=seen, actions=4, banks=records)
    return audit


def normalization_study(config, source, output, root, device, reference, replicate=0, check_only=False,
                        recalibrate_downstream=False):
    """Correct block-six BN1 only in saved fully shared candidates."""
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(config["training"]["threads"])
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    correction_reference = reference if recalibrate_downstream else None
    if correction_reference is not None:
        correction_complete = json.loads((reference / "complete.json").read_text())
        correction_protocol = json.loads((reference / "protocol.json").read_text())
        if (not correction_complete["all_passed"] or correction_complete["check_only"]
                or correction_complete["test_evaluated"] or correction_protocol["bn_recalibrated"]):
            raise ValueError("Downstream calibration requires the completed frozen-statistics correction")
        reference = Path(correction_protocol["reference"])
    previous = json.loads((reference / "protocol.json").read_text())
    complete = json.loads((reference / "complete.json").read_text())
    if not complete["all_passed"] or complete["check_only"] or complete["test_evaluated"]:
        raise ValueError("Normalization correction requires a completed validation localization")
    _, sources, cal, val, indices, source_records = inputs(config, source, root, device, replicate)
    if (previous["config"] != config or previous["sources"] != source_records
            or previous["calibration_indices"] != indices or previous["replicate"] != replicate):
        raise ValueError("Normalization reference has different sources/config/calibration")
    if correction_reference is not None:
        for key in ("config", "sources", "calibration_indices", "replicate"):
            if correction_protocol[key] != previous[key]:
                raise ValueError("Correction reference changed source/config/calibration")
    original = Path(previous["reference"])
    frozen = load_orbit_maps(reference / "frozen_maps.pt")
    variants = {method: [ZipMap(m["merge"], m["unmerge"], m["metadata"]) for m in frozen[method]]
                for method in BENCHMARK_METHODS}
    actions = [quotient_actions(m.unmerge, "C4") for m in variants["regular_equal"]]
    original_maps = load_orbit_maps(original / "block6/maps.pt")
    correction_maps = load_orbit_maps(correction_reference / "frozen_maps.pt") if correction_reference else None
    for method in BENCHMARK_METHODS:
        for a, b in zip(frozen[method], original_maps[method]):
            for key in ("merge", "unmerge"):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        if correction_maps is not None:
            for a, b in zip(frozen[method], correction_maps[method]):
                for key in ("merge", "unmerge"):
                    torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    output.mkdir(parents=True)
    torch.save(frozen, output / "frozen_maps.pt")
    protocol = dict(config=config, replicate=replicate, sources=source_records, calibration_indices=indices,
                    reference=str(reference.resolve()), original_benchmark=str(original.resolve()),
                    frozen_maps_sha256=checkpoint_sha256(reference / "frozen_maps.pt"),
                    intervention="fixed BN1 correction plus downstream BN moments" if recalibrate_downstream else "blocks.5.bn1 only",
                    methods=list(BENCHMARK_METHODS), variants=list(NORM_VARIANTS),
                    shared_blocks=6, readout="original fully shared final BN/ReLU and transported heads",
                    source_training=False, head_refitting=False, maps_refitted=False, matching_repeated=False,
                    bn_recalibrated=recalibrate_downstream,
                    downstream_parameters_and_statistics_frozen=not recalibrate_downstream,
                    downstream_statistics_only=recalibrate_downstream,
                    downstream_sites=["blocks.5.bn2", "final_bn"] if recalibrate_downstream else [],
                    statistics_rule="sequential eval-input pooled unbiased FP64 moments over training images and C4 actions" if recalibrate_downstream else None,
                    correction_reference=str(correction_reference.resolve()) if correction_reference else None,
                    coefficient_target="source evaluation BN transported as M D U and M b; diagonal versus full",
                    evaluation_only=True, test_evaluated=False, check_only=check_only,
                    implementation_sha256={str(p.relative_to(ROOT)): checkpoint_sha256(p) for p in (
                        Path(__file__).resolve(), ROOT / "experiments/planar/orbit_merging.py", ROOT / "merging/planar/zipit.py")})
    write_json(output / "protocol.json", protocol)
    images = next(iter(cal))[0][:config["merging"]["probe_examples"]].to(device)
    loader = (make_loader(Subset(val.dataset, range(min(32, len(val.dataset)))), config["training"], device, 0)
              if check_only else val)
    old_rows = json.loads((original / "results.json").read_text())
    rows, checks = [], {}
    target_prefix = "blocks.5.bn1."
    for method in BENCHMARK_METHODS:
        structured = method.startswith("regular_")
        assigned = actions if structured else None
        norm_maps = variants["regular_equal"] if structured else variants["official_scalar"]
        checkpoint = original / f"block6/{method}.pt"
        state = torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"]
        old = next(r for r in old_rows if r["method"] == method and r["shared_blocks"] == 6)
        def build(mode):
            model = ResidualBackboneMerge(sources, variants[method], assigned, norm_maps).to(device)
            model.load_state_dict(state, strict=True)
            matrix, bias, audit = correct_block6_bn1(model, sources, variants[method][2], mode,
                                                    actions[2] if structured else None)
            if correction_reference is not None:
                saved = torch.load(correction_reference / method / mode / "model.pt", map_location=device,
                                   weights_only=True)["state_dict"]
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, saved[key], atol=0, rtol=0)
                model.load_state_dict(saved, strict=True)
            return model.eval(), matrix, bias, audit
        condition_predictions = {}
        for mode in NORM_VARIANTS:
            path = output / method / mode
            path.mkdir(parents=True)
            model, matrix, bias, audit = build(mode)
            current = model.state_dict()
            if {k for k in current if not k.startswith(target_prefix)} != {k for k in state if not k.startswith(target_prefix)}:
                raise AssertionError("Normalization intervention changed non-target state schema")
            for key, value in state.items():
                if not key.startswith(target_prefix) or mode == "baseline" or (
                        mode == "transported_diagonal" and not key.endswith((".weight", ".bias"))):
                    torch.testing.assert_close(current[key], value, atol=0, rtol=0)
            checks[f"{method}_{mode}_non_target_state_exact"] = True
            if mode != "baseline":
                if (audit["target_matrix_relative_error"] > 2e-5
                        or audit["target_bias_max_absolute_error"] > 2e-5 + 2e-5*float(bias.abs().max())):
                    raise AssertionError("Normalization correction failed its affine target")
            calibration = None
            if recalibrate_downstream:
                frozen_state = {key: value.clone() for key, value in model.state_dict().items()}
                calibration = recalibrate_downstream_norms(model, cal, device,
                    min(128, config["merging"]["recalibration_examples"]) if check_only
                    else config["merging"]["recalibration_examples"])
                for key, value in model.state_dict().items():
                    allowed = key.startswith(("blocks.5.bn2.", "final_bn.")) and key.endswith(
                        (".running_mean", ".running_var", ".num_batches_tracked"))
                    if not allowed:
                        torch.testing.assert_close(value, frozen_state[key], atol=0, rtol=0)
                checks[f"{method}_{mode}_only_downstream_moments_changed"] = True
            torch.save(dict(matrix=matrix, bias=bias, audit=audit), path / "affine_target.pt")
            save_checkpoint(path / "model.pt", model, dict(method=method, normalization_variant=mode, config=config,
                            reference_checkpoint=str(checkpoint.resolve())))
            restored, _, _, _ = build(mode)
            restored.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True)["state_dict"], strict=True)
            restored.eval()
            with torch.inference_mode():
                torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
                hidden = backbone_equivariance(restored, images)
            metrics, predictions = study.evaluate(restored, loader, device)
            if structured and (hidden["relative_rms"] > 2e-5 or metrics["mean_invariance_error"] > 1e-8):
                raise AssertionError("Normalization intervention broke equivariance")
            if mode == "baseline" and not recalibrate_downstream:
                before = torch.load(original / f"block6/{method}_predictions.pt", weights_only=True)
                n = len(predictions["labels"])
                torch.testing.assert_close(predictions["labels"], before["labels"][:n], atol=0, rtol=0)
                torch.testing.assert_close(predictions["logits"], before["logits"][:n], atol=6e-5, rtol=5e-4)
                if not check_only:
                    for key in ("task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "joint_accuracy"):
                        if abs(metrics[key]-old[key]) > 1e-8:
                            raise AssertionError("Normalization baseline failed to reproduce cached metrics")
                checks[f"{method}_baseline_predictions_reproduced"] = True
            if method in ("official_scalar", "regular_equal") and mode == "transported_full":
                torch.testing.assert_close(predictions["logits"], condition_predictions["transported_diagonal"],
                                           atol=1e-4, rtol=1e-4)
                checks[f"{method}_diagonal_full_equivalent"] = True
            condition_predictions[mode] = predictions["logits"]
            row = dict(method=method, normalization_variant=mode, shared_blocks=6, replicate=replicate,
                       changed_module="blocks.5.bn2/final_bn running moments" if recalibrate_downstream else "blocks.5.bn1",
                       non_target_state_exact=True, strict_reload_passed=True,
                       reference_checkpoint_sha256=checkpoint_sha256(correction_reference / method / mode / "model.pt") if correction_reference else checkpoint_sha256(checkpoint),
                       hidden_equivariance=hidden, affine_audit=audit, source_training=False,
                       bn_recalibrated=recalibrate_downstream, downstream_calibration=calibration,
                       artifact_directory=str(path.resolve()), **metrics, **study.resources(restored),
                       inference_flops=inference_flops(restored, images[:1]))
            rows.append(row)
            torch.save(predictions, path / "predictions.pt")
            diagnostic = component_reconstruction(restored, sources, variants[method], cal, device,
                examples=8 if check_only else min(128, config["merging"]["recalibration_examples"]), reported_blocks=(6,))
            write_json(path / "component_reconstruction.json", diagnostic)
            write_json(output / "results.json", rows)
            print(f"{method}/{mode}: mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}", flush=True)
    write_json(output / "checks.json", checks)
    write_json(output / "complete.json", dict(all_passed=True, rows=len(rows), check_only=check_only,
               test_evaluated=False, one_shared_backbone=True,
               target="blocks.5.bn1 plus downstream running moments" if recalibrate_downstream else "blocks.5.bn1 only",
               non_target_state_exact=True, downstream_statistics_only=recalibrate_downstream))
    lines = ["# Block-six normalization transport intervention", "",
             ("Only block-six BN2 and final-BN running moments recalibrated sequentially on training images/four rotations. Baselines receive the identical procedure. All affine coefficients, maps, convolutions and heads stay fixed."
              if recalibrate_downstream else "All maps, convolutions, heads and other normalization parameters/statistics are frozen. No BN reset, gradients, or labels used to construct coefficients."),
             "Diagonal correction changes only gamma/beta; full transport replaces this evaluation BN with a fixed 1x1 affine operator.",
             "Tiny integration metrics are execution checks only." if check_only else "First pair; full validation; all four C4 actions. No performance improvement is assumed.", ""]
    for mode in NORM_VARIANTS:
        lines += [f"## {mode}", "", "| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        display_rows = [r for r in old_rows if r["shared_blocks"] is None] if not check_only else []
        display_rows += [r for r in rows if r["normalization_variant"] == mode and r["method"] != "regular_equal"]
        for r in display_rows:
            a = f"{100*r['task_a_accuracy']:.2f}" + ("*" if r["method"] == "model_b" else "")
            b = f"{100*r['task_b_accuracy']:.2f}" + ("*" if r["method"] == "model_a" else "")
            lines.append(f"| {BENCHMARK_NAMES[r['method']]} | {r['inference_flops']['total']/1e9:.3f} | {100*r['joint_accuracy']:.2f} | {a} | {b} | {100*r['mean_task_accuracy']:.2f} | {r['mean_invariance_error']:.2e} |")
        lines.append("")
    if correction_reference is not None:
        before_rows = json.loads((correction_reference / "results.json").read_text())
        lines += ["## Effect of downstream recalibration", "",
                  "| Method | Correction | Frozen Avg / Joint (%) | Recalibrated Avg / Joint (%) |", "|---|---|---:|---:|"]
        for row in rows:
            before = next(r for r in before_rows if r["method"] == row["method"]
                          and r["normalization_variant"] == row["normalization_variant"])
            lines.append(f"| {BENCHMARK_NAMES[row['method']]} | {row['normalization_variant']} | {100*before['mean_task_accuracy']:.2f} / {100*before['joint_accuracy']:.2f} | {100*row['mean_task_accuracy']:.2f} / {100*row['joint_accuracy']:.2f} |")
    lines += ["Source starred zeros indicate an absent other-task head. Equal-mean ablations and block-six component errors are saved separately in JSON.", ""]
    (output / "report.md").write_text("\n".join(lines))


def summarize_benchmark(config, directories, output):
    """Require the complete prescribed cohort; report paired means/sample SD."""
    import statistics
    if output.exists():
        raise FileExistsError(output)
    rows, seen, hashes, calibration, split = [], set(), set(), None, None
    expected = {(f"model_{task}", None) for task in ("a", "b")}
    expected |= {(method, depth) for method in BENCHMARK_METHODS for depth in (1, 2, 6)}
    for directory in directories:
        protocol = json.loads((directory / "protocol.json").read_text())
        complete = json.loads((directory / "complete.json").read_text())
        current = json.loads((directory / "results.json").read_text())
        replicate = protocol["replicate"]
        if (not complete["all_passed"] or complete["check_only"] or protocol["config"] != config
                or replicate in seen or replicate not in config["training"]["seeds"]
                or len(current) != len(expected) or complete["rows"] != len(current)
                or {(r["method"], r["shared_blocks"]) for r in current} != expected
                or any(r["replicate"] != replicate for r in current)):
            raise ValueError("Incomplete, duplicate or incompatible benchmark cohort")
        if calibration is None:
            calibration, split = protocol["calibration_indices"], protocol["evaluation_split"]
        if calibration != protocol["calibration_indices"] or split != protocol["evaluation_split"]:
            raise ValueError("Benchmark calibration or evaluation split differs")
        for source in protocol["sources"]:
            if source["sha256"] in hashes or checkpoint_sha256(Path(source["checkpoint"])) != source["sha256"]:
                raise ValueError("Repeated or changed source checkpoint")
            hashes.add(source["sha256"])
        seen.add(replicate)
        rows.extend(current)
    if seen != set(config["training"]["seeds"]):
        raise ValueError("Missing prescribed source pairs")
    aggregates = []
    metrics = ("joint_accuracy", "task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "mean_invariance_error")
    lines = ["# Residual benchmark summary", "",
             f"{config['training']['dataset']}; {len(seen)} independent pairs; {split}; output matching; mean ± sample SD.",
             "Source opposite-task heads are absent (*); reported zeros describe label coverage.",
             "FLOPs count convolution/matmul operations for all emitted heads and explicit maps; no latency claim.", ""]
    for depth in (1, 2, 6):
        lines += [f"## {depth} shared residual blocks", "", "| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for method in ("model_a", "model_b", "official_scalar", "scalar_fit_full", "regular_full", "regular_equal"):
            selected = [r for r in rows if r["method"] == method and r["shared_blocks"] in (None, depth)]
            if len(selected) != len(seen) or len({r["inference_flops"]["total"] for r in selected}) != 1:
                raise ValueError("Unpaired aggregate or inconsistent FLOPs")
            result = dict(method=method, display_name=BENCHMARK_NAMES[method], shared_blocks=depth,
                          pairs=len(seen), flops_g=selected[0]["inference_flops"]["total"] / 1e9,
                          **{key: dict(mean=statistics.mean(r[key] for r in selected),
                               sample_std=statistics.stdev(r[key] for r in selected) if len(seen) > 1 else 0.) for key in metrics})
            aggregates.append(result)
            if method != "regular_equal":
                accuracy = [f"{100*result[key]['mean']:.2f} ± {100*result[key]['sample_std']:.2f}" for key in metrics[:4]]
                if method == "model_a": accuracy[2] += "*"
                if method == "model_b": accuracy[1] += "*"
                lines.append(f"| {result['display_name']} | {result['flops_g']:.3f} | " + " | ".join(accuracy)
                             + f" | {result['mean_invariance_error']['mean']:.2e} |")
        lines.append("")
    output.mkdir(parents=True)
    write_json(output / "summary.json", dict(groups=aggregates, rows=rows, standard_deviation="sample ddof=1",
               evaluation_split=split, source_hashes_verified=len(hashes), inputs=[str(p.resolve()) for p in directories]))
    (output / "report.md").write_text("\n".join(lines) + "\n")
    write_json(output / "complete.json", dict(all_passed=True, pairs=len(seen), evaluation_split=split,
               test_evaluated=split == "test"))


def matched_depth_study(config, source, output, root, device, reference, replicate=0, check_only=False):
    """Add depths 3/4/5 to a completed matched study without fitting any map."""
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(config["training"]["threads"])
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    previous=json.loads((reference/"protocol.json").read_text())
    complete=json.loads((reference/"complete.json").read_text())
    if (not complete["all_passed"] or complete["check_only"] or complete["test_evaluated"]
            or not complete.get("matched_matchers") or complete.get("depth_extension")):
        raise ValueError("Depth extension requires the completed original matched study")
    _,sources,cal,val,indices,source_records=inputs(config,source,root,device,replicate)
    if (previous["config"]!=config or previous["sources"]!=source_records
            or previous["calibration_indices"]!=indices or previous["replicate"]!=replicate):
        raise ValueError("Depth reference changed source/config/calibration")
    saved=load_orbit_maps(reference/"block6/maps.pt")
    variants={method:[ZipMap(r["merge"],r["unmerge"],r["metadata"]) for r in sequence]
              for method,sequence in saved.items()}
    if not set((*MATCHED_METHODS,"ward_equal","regular_equal"))<=set(variants):
        raise ValueError("Depth reference is missing a partition/fit anchor")
    actions=[quotient_actions(m.unmerge,"C4") for m in variants["regular_equal"]]
    for method in ("regular_equal","regular_full"):
        for mapping in variants[method]: regular_map_audit(mapping)
    old_rows=json.loads((reference/"results.json").read_text())
    if len(old_rows)!=18:
        raise ValueError("Depth reference has incomplete matched results")
    output.mkdir(parents=True)
    torch.save(saved,output/"frozen_maps.pt")
    write_json(output/"protocol.json",dict(config=config,replicate=replicate,sources=source_records,
        calibration_indices=indices,reference=str(reference.resolve()),
        reference_maps_sha256=checkpoint_sha256(reference/"block6/maps.pt"),
        reference_results_sha256=checkpoint_sha256(reference/"results.json"),
        shared_blocks=[1,2,3,4,5,6],computed_shared_blocks=[3,4,5],anchor_shared_blocks=2,
        methods=list(MATCHED_METHODS),study="matched depth extension v1",check_only=check_only,
        maps_refitted=False,matching_repeated=False,source_training=False,head_refitting=False,
        test_evaluated=False,evaluation_split="validation",
        normalization="same partition-mean affine coefficients; identical training-only BN reset at each depth",
        normalization_caveat="regular BN is orbit-tied; scalar BN independent; no new affine correction at middle depths",
        implementation_sha256={str(p.relative_to(ROOT)):checkpoint_sha256(p) for p in (
            Path(__file__).resolve(),ROOT/"merging/planar/zipit.py",ROOT/"experiments/planar/orbit_merging.py")}))
    images=next(iter(cal))[0][:config["merging"]["probe_examples"]].to(device)
    checks=stage_prefix_checks(sources,images)
    loader=(make_loader(Subset(val.dataset,range(min(32,len(val.dataset)))),config["training"],device,0)
            if check_only else val)
    rows=[] if check_only else [dict(row,reused_reference=True) for row in old_rows]
    controls=[]
    for depth in (2,3,4,5):
        destination=output/f"block{depth}"
        destination.mkdir()
        for method in MATCHED_METHODS:
            structured=method=="regular_full"
            norm=variants["regular_equal"] if structured else variants[
                "ward_equal" if method=="ward_fit_full" else "official_scalar"]
            frozen_state=torch.load(reference/f"block6/{method}.pt",map_location=device,weights_only=True)["state_dict"]
            def build():
                model=ResidualStagePrefixMerge(sources,variants[method],depth,actions if structured else None,norm).to(device)
                own=model.state_dict()
                # Load the cached shared-prefix coefficients verbatim. Running
                # moments are then reset identically at each requested depth.
                prefix={key:value for key,value in frozen_state.items()
                        if key in own and key.startswith(("stem.","blocks."))}
                model.load_state_dict(dict(own,**prefix),strict=True)
                return model
            model=build()
            seen=recalibrate_batch_norm(model,cal,device,
                min(128,config["merging"]["recalibration_examples"]) if check_only else config["merging"]["recalibration_examples"])
            model.eval()
            for key,value in model.state_dict().items():
                if key.startswith(("stem.","blocks.")) and not key.endswith(
                        (".running_mean",".running_var",".num_batches_tracked")):
                    torch.testing.assert_close(value,frozen_state[key],atol=0,rtol=0)
            checks[f"block{depth}_{method}_cached_prefix_coefficients_exact"]=True
            checkpoint=destination/f"{method}.pt"
            save_checkpoint(checkpoint,model,dict(method=method,shared_blocks=depth,config=config,
                normalization_condition="baseline",reference=str(reference.resolve())))
            restored=build()
            restored.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["state_dict"],strict=True)
            restored.eval()
            with torch.inference_mode():
                torch.testing.assert_close(restored(images),model(images),atol=3e-5,rtol=3e-4)
                hidden=hidden_equivariance(restored,images)
            metrics,predictions=study.evaluate(restored,loader,device)
            if structured and (hidden["relative_rms"]>2e-5 or metrics["mean_invariance_error"]>1e-8):
                raise AssertionError("Middle-depth structured equivariance failed")
            torch.save(predictions,destination/f"{method}_predictions.pt")
            row=dict(method=method,shared_blocks=depth,replicate=replicate,normalization_condition="baseline",
                readout_policy="source_suffix",retained_source_convolution_blocks=6-depth,
                retained_source_final_bn_relu=True,strict_reload_passed=True,bn_reset_examples=seen,
                hidden_equivariance=hidden,artifact_directory=str(destination.resolve()),
                **metrics,**study.resources(restored),inference_flops=inference_flops(restored,images[:1]))
            if depth==2:
                if not check_only:
                    before=torch.load(reference/f"block2/{method}_predictions.pt",weights_only=True)
                    torch.testing.assert_close(predictions["labels"],before["labels"],atol=0,rtol=0)
                    torch.testing.assert_close(predictions["logits"],before["logits"],atol=6e-5,rtol=5e-4)
                    old=next(r for r in old_rows if r["method"]==method and r["shared_blocks"]==2)
                    for key in ("task_a_accuracy","task_b_accuracy","mean_task_accuracy","joint_accuracy"):
                        if abs(metrics[key]-old[key])>1e-8:
                            raise AssertionError("Two-block matched anchor failed to reproduce")
                    checks[f"{method}_two_block_predictions_reproduced"]=True
                controls.append(row)
                write_json(output/"anchor_checks.json",controls)
            else:
                rows.append(row)
                write_json(output/"results.json",rows)
            print(f"depth{depth}/{method}: mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}",flush=True)
    write_json(output/"checks.json",checks)
    write_json(output/"complete.json",dict(all_passed=True,rows=len(rows),check_only=check_only,
        test_evaluated=False,matched_matchers=True,depth_extension=True,maps_frozen=True,
        new_depths=[3,4,5],anchor_depth=2,cached_rows=0 if check_only else 18))


def summarize_matched(config, directories, output, replicates, extended=False):
    """Aggregate exactly the declared existing-source cohort, with paired deltas."""
    import statistics
    if output.exists():
        raise FileExistsError(output)
    cohort = set(replicates)
    if not cohort or len(cohort) != len(replicates) or not cohort <= set(config["training"]["seeds"]):
        raise ValueError("Select a distinct prescribed source cohort")
    expected = {(f"model_{t}",None,"source") for t in ("a","b")}
    depths=(1,2,3,4,5,6) if extended else (1,2,6)
    expected |= {(m,d,"baseline") for m in MATCHED_METHODS for d in depths}
    expected |= {(m,6,"transported_full_downstream") for m in MATCHED_METHODS}
    rows,seen,hashes,calibration = [],set(),set(),None
    for directory in directories:
        protocol = json.loads((directory/"protocol.json").read_text())
        complete = json.loads((directory/"complete.json").read_text())
        current = json.loads((directory/"results.json").read_text())
        pair = protocol["replicate"]
        actual = {(r["method"],r["shared_blocks"],r.get("normalization_condition","source")) for r in current}
        if (not complete["all_passed"] or complete["check_only"] or complete["test_evaluated"]
                or not complete.get("matched_matchers") or bool(complete.get("depth_extension") or complete.get("all_depths"))!=extended or protocol["config"] != config
                or pair in seen or pair not in cohort or len(current)!=len(expected) or actual!=expected
                or any(r["replicate"] != pair for r in current)):
            raise ValueError("Incomplete, duplicate or incompatible matched cohort")
        if calibration is None:
            calibration=protocol["calibration_indices"]
        if calibration!=protocol["calibration_indices"]:
            raise ValueError("Matched calibration selection differs across pairs")
        for source in protocol["sources"]:
            if source["sha256"] in hashes or checkpoint_sha256(Path(source["checkpoint"]))!=source["sha256"]:
                raise ValueError("Repeated or changed source checkpoint")
            hashes.add(source["sha256"])
        seen.add(pair)
        rows.extend(current)
    if seen!=cohort:
        raise ValueError("Missing declared matched source pairs")
    metrics=("joint_accuracy","task_a_accuracy","task_b_accuracy","mean_task_accuracy","mean_invariance_error")
    def stats(values):
        return dict(mean=statistics.mean(values), sample_std=statistics.stdev(values) if len(values)>1 else 0.)
    groups,deltas=[],[]
    lines=["# Matched fitted-matcher comparison", "",
           f"{config['training']['dataset']}; pairs {sorted(cohort)}; full validation/four C4 actions; mean ± sample SD.",
           "Same source inputs, scalar Pearson matrix, fitted raw-moment objective, ridge/strength and BN procedure. Structured normalization ties canonical regular orbits; scalar normalization remains independent.",
           "Ward differs only in allowed proposals/output action before fitting and the corresponding normalization tying; this is not an isolation of linear constraints from normalization.", ""]
    for depth,condition in [(d,"baseline") for d in depths]+[(6,"transported_full_downstream")]:
        lines += [f"## {depth} shared blocks; {condition}", "",
                  "| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for method in ("model_a","model_b",*MATCHED_METHODS):
            selected=[r for r in rows if r["method"]==method and (r["shared_blocks"] is None or
                (r["shared_blocks"]==depth and r["normalization_condition"]==condition))]
            if len(selected)!=len(cohort) or len({r["inference_flops"]["total"] for r in selected})!=1:
                raise ValueError("Unpaired matched aggregate or inconsistent FLOPs")
            result=dict(method=method,shared_blocks=depth,normalization_condition=condition,pairs=len(cohort),
                flops_g=selected[0]["inference_flops"]["total"]/1e9,
                joint_score_rule=selected[0].get("joint_score_rule","task_softmax"),
                **{key:stats([r[key] for r in selected]) for key in metrics})
            result['pairs_with_failed_partition_duplicate_diagnostic']=sum(
                not r.get('partition_duplicate_diagnostic',{}).get('mean_copy_recovery_passed',True) for r in selected)
            groups.append(result)
            cells=[f"{100*result[key]['mean']:.2f} ± {100*result[key]['sample_std']:.2f}" for key in metrics[:4]]
            if method=="model_a" and not selected[0]['tasks']['b']['supported']: cells[2]+="*"
            if method=="model_b" and not selected[0]['tasks']['a']['supported']: cells[1]+="*"
            dagger="†" if result['pairs_with_failed_partition_duplicate_diagnostic'] else ""
            lines.append(f"| {BENCHMARK_NAMES[method]}{dagger} | {result['flops_g']:.3f} | "+" | ".join(cells)+f" | {result['mean_invariance_error']['mean']:.2e} |")
        for left,right in (("regular_full","ward_fit_full"),("ward_fit_full","scalar_fit_full"),
                           ("scalar_fit_full","official_scalar")):
            differences=[]
            for pair in sorted(cohort):
                def lookup(method):
                    return next(r for r in rows if r['replicate']==pair and r['method']==method
                        and r['shared_blocks']==depth and r['normalization_condition']==condition)
                a,b=lookup(left),lookup(right)
                differences.append(dict(replicate=pair,**{key:a[key]-b[key] for key in metrics[:4]}))
            deltas.append(dict(left=left,right=right,shared_blocks=depth,normalization_condition=condition,
                paired_rows=differences,**{key:stats([r[key] for r in differences]) for key in metrics[:4]}))
        lines.append("")
    lines += ["Starred zeros mean absent other-task heads; CLIP source rows score all ten prototypes. FLOPs count convolutions/matmul for all emitted heads and explicit maps; no latency claim. Sample SD is across source pairs, not across images. Test remains reserved.", ""]
    lines += ["† At least one pair has a failed initial-partition mean/copy duplicate diagnostic; see raw rows for counts. This is not a measurement of the subsequent fitted map. Strict transport and exact-copy controls remain separate.", ""]
    output.mkdir(parents=True)
    write_json(output/"summary.json",dict(groups=groups,paired_deltas=deltas,rows=rows,
        dataset=config['training']['dataset'],replicates=sorted(cohort),source_hashes_verified=len(hashes),
        inputs=[str(p.resolve()) for p in directories],standard_deviation="sample ddof=1"))
    (output/"report.md").write_text("\n".join(lines))
    write_json(output/"complete.json",dict(all_passed=True,pairs=len(cohort),test_evaluated=False))


def summarize_width(manifest_path, output):
    """Validate frozen width cohorts and report balanced depth/cost curves."""
    import csv
    import statistics

    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text())
    matched = set(manifest['matched_replicates'])
    if not matched or len(matched) != len(manifest['matched_replicates']):
        raise ValueError('Declare distinct matched seed pairs')
    expected = {(f'model_{t}', None, 'source') for t in ('a', 'b')}
    expected |= {(m, d, 'baseline') for m in MATCHED_METHODS for d in range(1, 7)}
    expected |= {(m, 6, 'transported_full_downstream') for m in MATCHED_METHODS}
    base_training = base_architecture = base_merging = calibration = None
    rows, seen, hashes, widths, native_counts = [], set(), set(), set(), {}
    for cohort in manifest['cohorts']:
        config, width = cohort['config'], cohort['width']
        training = {k: v for k, v in config['training'].items() if k != 'seeds'}
        architecture = {k: v for k, v in config['architecture'].items() if k != 'fields'}
        merging = {k: v for k, v in config['merging'].items() if k != 'status'}
        if base_training is None:
            base_training, base_architecture, base_merging = training, architecture, merging
        if (training != base_training or architecture != base_architecture or merging != base_merging
                or training.get('dataset') != 'cifar10' or 'readout' in architecture
                or not isinstance(width, int) or width < 1
                or config['architecture']['fields'] != [width * f for f in manifest['base_fields']]
                or len(cohort['input_dirs']) != len(cohort['replicates'])
                or len(set(cohort['replicates'])) != len(cohort['replicates'])):
            raise ValueError('Width study changes more than width or seed cohort')
        widths.add(width)
        for path, replicate in zip(cohort['input_dirs'], cohort['replicates']):
            directory = Path(path)
            protocol = json.loads((directory / 'protocol.json').read_text())
            complete = json.loads((directory / 'complete.json').read_text())
            current = json.loads((directory / 'results.json').read_text())
            actual = {(r['method'], r['shared_blocks'], r.get('normalization_condition', 'source')) for r in current}
            if (not complete['all_passed'] or complete['check_only'] or complete['test_evaluated']
                    or complete.get('evaluation_split', 'validation') != 'validation'
                    or not complete.get('matched_matchers')
                    or not (complete.get('depth_extension') or complete.get('all_depths'))
                    or protocol['config'] != config or protocol['replicate'] != replicate
                    or replicate not in config['training']['seeds'] or (width, replicate) in seen
                    or len(current) != 30 or actual != expected
                    or any(r['replicate'] != replicate or r.get('joint_score_rule', 'task_softmax') != 'task_softmax'
                           for r in current)):
                raise ValueError('Incomplete, duplicate or incompatible width cohort')
            if calibration is None:
                calibration = protocol['calibration_indices']
            if calibration != protocol['calibration_indices']:
                raise ValueError('Width study calibration selection differs')
            source_parameters = []
            if len(protocol['sources']) != 2 or {s['task'] for s in protocol['sources']} != {'a', 'b'}:
                raise ValueError('Expected two distinct task sources')
            for source in protocol['sources']:
                checkpoint = Path(source['checkpoint'])
                if source['sha256'] in hashes or checkpoint_sha256(checkpoint) != source['sha256']:
                    raise ValueError('Repeated or changed source checkpoint')
                if source['seed'] != replicate + (10000 if source['task'] == 'b' else 0):
                    raise ValueError('Source initialization seed differs')
                hashes.add(source['sha256'])
                payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
                source_parameters.append(payload['architecture']['trainable_parameters'])
            if source_parameters[0] != source_parameters[1] or native_counts.get(width, source_parameters[0]) != source_parameters[0]:
                raise ValueError('Native source capacity differs within a width')
            native_counts[width] = source_parameters[0]
            seen.add((width, replicate))
            a, b = [next(r for r in current if r['method'] == f'model_{t}') for t in ('a', 'b')]
            specialist_mean = (a['task_a_accuracy'] + b['task_b_accuracy']) / 2
            pair_flops = a['inference_flops']['total'] + b['inference_flops']['total']
            for row in current:
                rows.append(dict(row, width=width, native_source_parameters=source_parameters[0],
                    source_own_task_mean=specialist_mean,
                    retention_ratio=row['mean_task_accuracy'] / specialist_mean,
                    accuracy_change_pp=100 * (row['mean_task_accuracy'] - specialist_mean),
                    flops_g=row['inference_flops']['total'] / 1e9,
                    flops_fraction_of_source_pair=row['inference_flops']['total'] / pair_flops,
                    flops_savings_percent=100 * (1 - row['inference_flops']['total'] / pair_flops)))
    if len(widths) < 2 or any(not matched <= {p for w, p in seen if w == width} for width in widths):
        raise ValueError('Every width needs all matched seed pairs')

    def stats(values):
        return dict(mean=statistics.mean(values), sample_std=statistics.stdev(values) if len(values) > 1 else 0.)

    metrics = ('joint_accuracy', 'task_a_accuracy', 'task_b_accuracy', 'mean_task_accuracy',
               'mean_invariance_error', 'source_own_task_mean', 'retention_ratio', 'accuracy_change_pp',
               'flops_g', 'flops_fraction_of_source_pair', 'flops_savings_percent')
    groups, deltas = [], []
    for scope in ('matched', 'all_available'):
        for width in sorted(widths):
            selected = [r for r in rows if r['width'] == width and (scope != 'matched' or r['replicate'] in matched)]
            for depth, condition in [(d, 'baseline') for d in range(1, 7)] + [(6, 'transported_full_downstream')]:
                for method in ('model_a', 'model_b', *MATCHED_METHODS):
                    values = [r for r in selected if r['method'] == method and (r['shared_blocks'] is None or
                        (r['shared_blocks'] == depth and r['normalization_condition'] == condition))]
                    groups.append(dict(scope=scope, width=width, shared_blocks=depth, normalization_condition=condition,
                        method=method, pairs=len(values), native_source_parameters=native_counts[width],
                        failed_partition_diagnostics=sum(not r.get('partition_duplicate_diagnostic', {}).get('mean_copy_recovery_passed', True) for r in values),
                        **{key: stats([r[key] for r in values]) for key in metrics}))
                eq = [r for r in selected if r['method'] == 'regular_full' and r['shared_blocks'] == depth and r['normalization_condition'] == condition]
                differences = []
                for row in eq:
                    scalar = next(r for r in selected if r['method'] == 'scalar_fit_full' and r['replicate'] == row['replicate']
                                  and r['shared_blocks'] == depth and r['normalization_condition'] == condition)
                    differences.append(dict(replicate=row['replicate'], difference_pp=100 * (row['mean_task_accuracy'] - scalar['mean_task_accuracy'])))
                deltas.append(dict(scope=scope, width=width, shared_blocks=depth, normalization_condition=condition,
                                   pairs=len(differences), paired_rows=differences, **stats([r['difference_pp'] for r in differences])))
    output.mkdir(parents=True)
    write_json(output / 'summary.json', dict(groups=groups, paired_deltas=deltas, rows=rows,
        manifest=str(manifest_path.resolve()), source_hashes_verified=len(hashes), matched_replicates=sorted(matched),
        standard_deviation='sample ddof=1', test_evaluated=False))
    with (output / 'curves.csv').open('w', newline='') as handle:
        flat = [{k: v for k, v in g.items() if not isinstance(v, dict)} |
                {f'{k}_{part}': v[part] for k, v in g.items() if isinstance(v, dict) for part in ('mean', 'sample_std')}
                for g in groups]
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines = ['# CIFAR-10 width–compression study', '',
             f'Matched pairs {sorted(matched)} across widths {sorted(widths)}; mean ± sample SD. Validation only.',
             'Sharing depth varies at fixed half-concatenated width. Curves measure arithmetic cost, not latency.',
             'Each width has separately trained sources; width can change source quality as well as mergeability.',
             'Retention is merged task-average accuracy divided by the mean of the two specialists on their own tasks.', '',
             '| Width | Native parameters/source | Available pairs |', '|---|---:|---:|']
    for width in sorted(widths):
        lines.append(f'| ×{width} | {native_counts[width]:,} | {sum(w == width for w, _ in seen)} |')
    for scope in ('matched', 'all_available'):
        for width in sorted(widths):
            for depth, condition in [(d, 'baseline') for d in range(1, 7)] + [(6, 'transported_full_downstream')]:
                lines += ['', f'## {scope}: width ×{width}, {depth} shared blocks, {condition}', '',
                          '| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |',
                          '|---|---:|---:|---:|---:|---:|---:|']
                for g in [g for g in groups if (g['scope'], g['width'], g['shared_blocks'], g['normalization_condition']) == (scope, width, depth, condition)]:
                    cells = [f"{100*g[k]['mean']:.2f} ± {100*g[k]['sample_std']:.2f}" for k in metrics[:4]]
                    if g['method'] == 'model_a': cells[2] += '*'
                    if g['method'] == 'model_b': cells[1] += '*'
                    dagger = '†' if g['failed_partition_diagnostics'] else ''
                    lines.append(f"| {BENCHMARK_NAMES[g['method']]}{dagger} | {g['flops_g']['mean']:.3f} | " + ' | '.join(cells) + f" | {g['mean_invariance_error']['mean']:.2e} |")
    lines += ['', '*Absent opposite-task head. †Failed automatic initial-partition diagnostic; required transport controls are separate.',
              'All-available width cohorts can have different sample sizes; use matched pairs for width comparisons.',
              'A smaller scalar–equivariant gap is an empirical question, not an assumed outcome. Two matched pairs do not establish equivalence.', '']
    (output / 'report.md').write_text('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(zip(MATCHED_METHODS, ('#777777', '#d95f02', '#7570b3', '#1b9e77')))
    fig, axes = plt.subplots(2, len(widths), figsize=(5 * len(widths), 8), squeeze=False, sharey='row')
    for column, width in enumerate(sorted(widths)):
        for method in MATCHED_METHODS:
            curve = sorted([g for g in groups if g['scope'] == 'matched' and g['width'] == width and g['method'] == method
                            and g['normalization_condition'] == 'baseline'], key=lambda g: g['shared_blocks'])
            for row, metric, scale, ylabel in ((0, 'mean_task_accuracy', 100, 'Task-average accuracy (%)'),
                                               (1, 'retention_ratio', 100, 'Retention relative to specialists (%)')):
                axes[row, column].errorbar([g['flops_savings_percent']['mean'] for g in curve],
                    [scale * g[metric]['mean'] for g in curve], yerr=[scale * g[metric]['sample_std'] for g in curve],
                    marker='o', capsize=3, color=colors[method], label=BENCHMARK_NAMES[method])
                axes[row, column].set(xlabel='FLOP reduction versus both sources (%)', ylabel=ylabel, title=f'Width ×{width}, matched pairs')
                axes[row, column].grid(alpha=.2)
        for g in curve:
            axes[0, column].annotate(str(g['shared_blocks']), (g['flops_savings_percent']['mean'], 100 * g['mean_task_accuracy']['mean']), xytext=(4, 4), textcoords='offset points', fontsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    for suffix in ('png', 'pdf'): fig.savefig(output / f'width_compression.{suffix}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for depth in range(1, 7):
        values = sorted([r for r in deltas if r['scope'] == 'matched' and r['shared_blocks'] == depth
                         and r['normalization_condition'] == 'baseline'], key=lambda r: r['width'])
        ax.errorbar([native_counts[r['width']] for r in values], [r['mean'] for r in values],
                    yerr=[r['sample_std'] for r in values], marker='o', capsize=3, label=f'{depth} shared blocks')
    ax.axhline(0, color='black', linewidth=1)
    ax.set(xscale='log', xlabel='Native trainable parameters per source', ylabel='Equivariant − fitted scalar task-average accuracy (pp)',
           title='Paired performance difference across capacity')
    ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
    for suffix in ('png', 'pdf'): fig.savefig(output / f'capacity_gap.{suffix}', dpi=180)
    plt.close(fig)
    write_json(output / 'complete.json', dict(all_passed=True, rows=len(rows), source_hashes_verified=len(hashes), test_evaluated=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "merge", "compare-locations", "compare-representations", "pair-study", "depth-study", "full-study", "benchmark", "benchmark-summary", "matched", "matched-summary", "variant-merge", "matched-depth", "matched-depth-summary", "width-summary", "localize", "normalization"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--study-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--recalibrate-downstream", action="store_true",
                        help="normalization only: reference a completed correction and update downstream BN moments")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--replicates", type=int, nargs="+")
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--input-dirs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == 'width-summary':
        if args.study_manifest is None:
            parser.error('width-summary requires --study-manifest')
        summarize_width(args.study_manifest, args.output_dir)
        return
    if args.config is None or args.source_dir is None:
        parser.error('--config and --source-dir are required')
    if args.recalibrate_downstream and args.command != "normalization":
        parser.error("--recalibrate-downstream requires normalization")
    if args.command == "matched-depth":
        if args.reference_dir is None:
            parser.error("matched-depth requires the completed matched-study reference")
        matched_depth_study(load_config(args.config),args.source_dir,args.output_dir,args.data_root,
                            torch.device(args.device),args.reference_dir,args.replicate,args.check_only)
        return
    if args.command in ("matched-summary","matched-depth-summary"):
        if not args.input_dirs or not args.replicates:
            parser.error("matched-summary requires --input-dirs and the frozen --replicates cohort")
        summarize_matched(load_config(args.config),args.input_dirs,args.output_dir,args.replicates,
                          extended=args.command=="matched-depth-summary")
        return
    if args.command == "normalization":
        if args.reference_dir is None:
            parser.error("normalization requires the completed localization reference")
        normalization_study(load_config(args.config), args.source_dir, args.output_dir, args.data_root,
                            torch.device(args.device), args.reference_dir, args.replicate, args.check_only,
                            args.recalibrate_downstream)
        return
    if args.command == "localize":
        if args.reference_dir is None:
            parser.error("localize requires the completed frozen benchmark reference")
        localize_study(load_config(args.config), args.source_dir, args.output_dir, args.data_root,
                       torch.device(args.device), args.reference_dir, args.replicate, args.check_only)
        return
    if args.command == "benchmark-summary":
        if not args.input_dirs:
            parser.error("benchmark-summary requires --input-dirs for all prescribed pairs")
        summarize_benchmark(load_config(args.config), args.input_dirs, args.output_dir)
        return
    if args.command in ("benchmark", "matched", "variant-merge"):
        benchmark_study(load_config(args.config), args.source_dir, args.output_dir, args.data_root,
                        torch.device(args.device), args.replicate, args.check_only,
                        args.evaluation_split, args.reference_dir, matched=args.command in ("matched","variant-merge"),
                        all_depths=args.command=="variant-merge")
        return
    if args.command=="full-study":
        if args.reference_dir is None:
            parser.error("full-study requires the completed two-block depth reference")
        full_study(load_config(args.config),args.source_dir,args.output_dir,args.data_root,
                   torch.device(args.device),args.reference_dir,args.replicate,args.check_only)
        return
    if args.command == "depth-study":
        if args.reference_dir is None:
            parser.error("depth-study requires --reference-dir for the completed pair comparison")
        depth_study(load_config(args.config), args.source_dir, args.output_dir,
                    args.data_root, torch.device(args.device), args.reference_dir,
                    args.replicate, args.check_only)
        return
    if args.command == "pair-study":
        if args.check_only:
            parser.error("pair-study repeats the full pilot; use check for integration gates")
        pair_study(load_config(args.config), args.source_dir, args.output_dir,
                   args.data_root, torch.device(args.device), args.replicate)
        return
    if args.command in ("compare-locations", "compare-representations"):
        if args.reference_dir is None:
            parser.error("Controlled comparison requires --reference-dir")
        comparison = compare_locations if args.command == "compare-locations" else compare_representations
        comparison(load_config(args.config), args.source_dir, args.output_dir,
                          args.data_root, torch.device(args.device), args.reference_dir, args.check_only,
                          replicate=args.replicate)
        return
    run(
        load_config(args.config),
        args.source_dir,
        args.output_dir,
        args.data_root,
        torch.device(args.device),
        args.command == "check",
        replicate=args.replicate,
    )


if __name__ == "__main__":
    main()

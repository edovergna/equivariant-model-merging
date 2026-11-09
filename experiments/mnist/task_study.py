"""Separate-task finite-group CNN study with shared convolution prefixes and original heads.

The scalar control uses the pinned official matcher and an explicit exported
tensor-model adapter. No arbitrary channel map is pushed through group max-pooling.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import statistics
import time

import torch
from torch import nn
from torch.utils.data import Subset

from common.runtime import (
    environment_info,
    save_checkpoint,
    seed_everything,
    select_device,
    write_json,
)
from common.zipit_reference import official
from experiments.mnist.data import training_data
from experiments.mnist.disjoint_tasks import (
    TASKS,
    _load_endpoint,
    build_task_model,
    train_endpoints,
)
from experiments.mnist.finite_group import planar_group
from experiments.mnist.models import KERNELS, PADDINGS
from experiments.mnist.run import checkpoint_sha256, make_loader, symmetry_actions, validate_config
from experiments.mnist.study import canonical_state, hidden_equivariance, representation_metadata
from experiments.mnist.zipit import ZipMap, _merge_weight, match_zipit, recalibrate_batch_norm
from experiments.mnist.zipit_eq import RegularZipMap, expand_equivariant_model, match_regular_zipit

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/mnist/stage1_disjoint_c4.json"
METHODS = ("official_scalar", "custom_scalar", "phase_blind_fields", "group_aware")


def channel_map(value):
    if isinstance(value, ZipMap):
        return value
    return ZipMap(value.channel_merge, value.channel_unmerge, value.metadata)


def identity_maps(fields, group_order=4):
    result = []
    for fields_at_layer in fields:
        identity = torch.eye(fields_at_layer)
        m, u = 0.5 * torch.cat((identity, identity), 1), torch.cat((identity, identity))
        result.append(
            RegularZipMap(
                m,
                u,
                torch.kron(m, torch.eye(group_order)),
                torch.kron(u, torch.eye(group_order)),
                {},
            )
        )
    return result


def apply_block(model, index, value):
    value = model.convs[index](value)
    if model.tied_batch_norm:
        shape = value.shape
        value = model.batch_norms[index](
            value.reshape(shape[0], model.fields[index], model.group_order, *shape[2:])
        ).reshape(shape)
    else:
        value = model.batch_norms[index](value)
    value = torch.relu(value)
    if index in (1, 3):
        value = model._pool(value, getattr(model, f"pool{1 if index == 1 else 2}_filter"), 2, 2)
    return value


class PrefixTaskMerge(nn.Module):
    """Physically retain one prefix and two suffixes; absorb boundary U into Conv.

    At depth six, decode by exact copy indices before each source's group pool.
    The source classification heads, including their 64-unit hidden layers,
    remain separate. This avoids the historical approximate pooled_unmerge rule.
    """

    def __init__(self, sources, maps, depth, normalization_maps=None):
        super().__init__()
        if depth not in range(1, 7):
            raise ValueError("Prefix depth must be 1..6 convolutions")
        self.depth = depth
        self.prefix = copy.deepcopy(sources[0])
        self.prefix.convs = self.prefix.convs[:depth]
        self.prefix.batch_norms = self.prefix.batch_norms[:depth]
        self.prefix.relus = self.prefix.relus[:depth]
        self.prefix.fully_net = nn.Identity()
        del self.prefix.pool3_filter
        self.suffixes = nn.ModuleList(copy.deepcopy(source) for source in sources)
        previous = torch.cat((torch.eye(1), torch.eye(1)))
        with torch.no_grad():
            for index in range(depth):
                mapping = channel_map(maps[index])
                target = self.prefix.convs[index].weight
                target.copy_(
                    _merge_weight(
                        sources[0].convs[index].weight,
                        sources[1].convs[index].weight,
                        mapping.merge.to(target),
                        previous.to(target),
                        target.shape,
                    )
                )
                # Regular field BN has one affine/moment value per field.
                bn_maps = maps if normalization_maps is None else normalization_maps
                bn_mapping = channel_map(bn_maps[index])
                bn_merge = (
                    bn_maps[index].field_merge if self.prefix.tied_batch_norm else bn_mapping.merge
                )
                for name in ("weight", "bias", "running_mean", "running_var"):
                    values = torch.cat(
                        [getattr(source.batch_norms[index], name) for source in sources]
                    )
                    getattr(self.prefix.batch_norms[index], name).copy_(
                        bn_merge.to(values) @ values
                    )
                previous = mapping.unmerge
            for origin, suffix in enumerate(self.suffixes):
                unmerge = previous.chunk(2)[origin]
                if depth < 6:
                    weight = suffix.convs[depth].weight
                    weight.copy_(torch.einsum("oihw,ij->ojhw", weight, unmerge.to(weight)))
                else:
                    # All current unmerge maps are binary copy/phase permutations.
                    torch.testing.assert_close(unmerge.sum(1), torch.ones(unmerge.shape[0]))
                    if not torch.all((unmerge == 0) | (unmerge == 1)):
                        raise ValueError("Group-pool boundary requires an exact copy decoder")
                    suffix.register_buffer("boundary_indices", unmerge.argmax(1))
                # Remove all source prefix parameters, not just their execution.
                for index in range(depth):
                    suffix.convs[index] = nn.Identity()
                    suffix.batch_norms[index] = nn.Identity()
                    suffix.relus[index] = nn.Identity()
                del suffix.mask

    def shared_features(self, images):
        value = images * self.prefix.mask
        for index in range(self.depth):
            value = apply_block(self.prefix, index, value)
        return value

    def forward(self, images, task=None):
        shared = self.shared_features(images)
        outputs = []
        suffixes = self.suffixes if task is None else [self.suffixes[{"a": 0, "b": 1}[task]]]
        for suffix in suffixes:
            value = shared
            if self.depth == 6:
                value = value.index_select(1, suffix.boundary_indices)
            for index in range(self.depth, 6):
                value = apply_block(suffix, index, value)
            value = suffix._pool(value, suffix.pool3_filter, 1, 0)
            value = (
                value.reshape(len(value), suffix.fields[-1], suffix.group_order, *value.shape[2:])
                .max(2)
                .values
            )
            outputs.append(suffix.fully_net(value.flatten(1)))
        return torch.cat(outputs, dim=1) if task is None else outputs[0]


class SourcePair(nn.Module):
    def __init__(self, sources):
        super().__init__()
        self.sources = nn.ModuleList(sources)

    def forward(self, images, task=None):
        if task is not None:
            return self.sources[{"a": 0, "b": 1}[task]](images)
        return torch.cat([source(images) for source in self.sources], 1)


class TaskSource(nn.Module):
    def __init__(self, source, task):
        super().__init__()
        self.source, self.task = source, task

    def forward(self, images):
        logits = self.source(images)
        missing = torch.zeros_like(logits)
        return torch.cat((logits, missing) if self.task == "a" else (missing, logits), 1)


@torch.inference_mode()
def collect_statistics(sources, loader, device, examples, samples_per_batch, group_name="C4"):
    """One shared spatial sample set yields scalar and relative-field statistics."""
    group = planar_group(group_name)
    values, handles = {}, []
    for origin, source in enumerate(sources):
        source.eval()
        for index, relu in enumerate(source.relus):
            handles.append(
                relu.register_forward_hook(
                    lambda _m, _i, output, key=(origin, index): values.__setitem__(key, output)
                )
            )
    records = [
        dict(
            sum=torch.zeros(2 * group.order * fields, dtype=torch.float64),
            product=torch.zeros(
                2 * group.order * fields, 2 * group.order * fields, dtype=torch.float64
            ),
            count=0,
        )
        for fields in sources[0].fields
    ]
    seen = 0
    try:
        for images, _ in loader:
            if seen >= examples:
                break
            images = images[: examples - seen].to(device)
            for _, action in symmetry_actions(group_name):
                for source in sources:
                    source(action(images))
                for index, record in enumerate(records):
                    rows = [
                        values[origin, index]
                        .permute(0, 2, 3, 1)
                        .reshape(-1, values[origin, index].shape[1])
                        for origin in range(2)
                    ]
                    selected = torch.linspace(
                        0, len(rows[0]) - 1, min(len(rows[0]), samples_per_batch), device=device
                    ).long()
                    joint = torch.cat([row.index_select(0, selected) for row in rows], 1).double()
                    record["sum"] += joint.sum(0).cpu()
                    record["product"] += (joint.T @ joint).cpu()
                    record["count"] += len(joint)
            seen += len(images)
    finally:
        for handle in handles:
            handle.remove()
    if seen != examples:
        raise ValueError("Insufficient calibration examples")
    return records


def similarities(record, group_name="C4"):
    group = planar_group(group_name)
    order = group.order
    total, product, n = record["sum"], record["product"], record["count"]
    covariance = (product - torch.outer(total, total) / n) / (n - 1)
    variance = covariance.diag().clamp_min(0)
    scale = variance.sqrt()
    scalar = (covariance / torch.outer(scale, scale).clamp_min(1e-7)).clamp(-1, 1).float()
    fields = len(total) // order
    field_sum = total.reshape(fields, order).sum(1)
    field_squares = product.diag().reshape(fields, order).sum(1)
    count = order * n
    field_scale = ((field_squares - field_sum.square() / count) / (count - 1)).clamp_min(0).sqrt()
    blocks = product.reshape(fields, order, fields, order)
    relative = []
    for phase in range(order):
        indices = group.right_action_indices(phase)
        cross = sum(blocks[:, g, :, indices[g]] for g in range(order))
        cov = (cross - torch.outer(field_sum, field_sum) / count) / (count - 1)
        relative.append((cov / torch.outer(field_scale, field_scale).clamp_min(1e-7)).clamp(-1, 1))
    return (
        scalar,
        torch.stack(relative).float(),
        dict(inactive_scalar_coordinates=int((variance < 1e-12).sum())),
    )


def make_maps(statistics, method, alpha, beta, group_name="C4"):
    functions, _ = official()
    group = planar_group(group_name)
    result = []
    for record in statistics:
        scalar, relative, diagnostic = similarities(record, group_name)
        if method == "official_scalar":
            m, u = functions["match_tensors_zipit"](
                {"cossim": scalar.clone()}, r=0.5, a=alpha, b=beta
            )
            result.append(ZipMap(m, u, dict(official=True, **diagnostic)))
        elif method == "custom_scalar":
            result.append(match_zipit(scalar, alpha, beta))
        else:
            result.append(
                match_regular_zipit(
                    relative, group, alpha, beta, alignments=method == "group_aware"
                )
            )
    return result


def map_checks(maps, fields, require_equivariant, group_name="C4"):
    group = planar_group(group_name)
    result = []
    for value, count in zip(maps, fields):
        mapping = channel_map(value)
        identity = torch.eye(group.order * count)
        mu_error = (mapping.merge @ mapping.unmerge - identity).abs().max().item()
        if mu_error > 2e-5:
            raise AssertionError(f"Merge/unmerge inverse error: {mu_error}")
        commutator = 0.0
        for element in range(group.order):
            rho = torch.kron(torch.eye(count), group.left_regular_matrix(element))
            source = torch.block_diag(rho, rho)
            commutator = max(
                commutator,
                (mapping.merge @ source - rho @ mapping.merge).abs().max().item(),
                (mapping.unmerge @ rho - source @ mapping.unmerge).abs().max().item(),
            )
        if require_equivariant and commutator > 1e-6:
            raise AssertionError("Structured map does not intertwine")
        result.append(
            dict(
                merge_shape=list(mapping.merge.shape),
                mu_error=mu_error,
                canonical_regular_intertwiner_error=commutator,
            )
        )
    return result


def automatic_duplicate_audit(records, alpha, betas, group_name="C4", matching=None):
    """Measure official automatic self-matching separately from the oracle gate.

    Raw second moments expose loss even in nonzero constant coordinates, for
    which Pearson correlation is undefined. This diagnostic never changes scores.
    """
    functions, _ = official()
    result = []
    for beta in betas:
        for layer, record in enumerate(records):
            width = len(record["sum"]) // 2
            for origin in range(2):
                select = slice(origin * width, (origin + 1) * width)
                total, product = record["sum"][select], record["product"][select, select]
                duplicate = dict(
                    sum=torch.cat((total, total)),
                    product=product.repeat(2, 2),
                    count=record["count"],
                )
                score, _, diagnostic = similarities(duplicate, group_name)
                if matching is None:
                    m, u = functions["match_tensors_zipit"](
                        {"cossim": score.clone()}, r=0.5, a=alpha, b=beta
                    )
                else:
                    mapping = matching(score, width)
                    m, u = mapping.merge, mapping.unmerge
                error = torch.eye(2 * width, dtype=torch.float64) - u.double() @ m.double()
                numerator = torch.trace(error @ duplicate["product"] @ error.T).clamp_min(0)
                denominator = duplicate["product"].diag().sum().clamp_min(1e-30)
                rms = (numerator / denominator).sqrt().item()
                result.append(
                    dict(
                        beta=beta,
                        layer=layer + 1,
                        origin=origin,
                        activation_relative_rms=rms,
                        recovery_passed=rms < 2e-5,
                        **diagnostic,
                    )
                )
    return result


@torch.inference_mode()
def evaluate(model, loader, device, supported=("a", "b"), group_name="C4"):
    model.eval()
    logits, targets = [], []
    for images, labels in loader:
        values = torch.stack(
            [model(action(images.to(device))).cpu() for _, action in symmetry_actions(group_name)],
            1,
        )
        logits.append(values)
        targets.append(labels)
    scores, labels = torch.cat(logits), torch.cat(targets)
    probabilities = torch.cat([scores[:, :, :5].softmax(-1), scores[:, :, 5:].softmax(-1)], -1)
    # A single shared-prototype output has directly comparable cosine scores.
    # Retained task-specific suffixes keep the official per-task softmax rule.
    joint_rule=getattr(model,"joint_score_policy","task_softmax")
    if joint_rule not in ("task_softmax","shared_prototype_cosine"):
        raise ValueError("Unknown joint score policy")
    joint_scores = scores.clone() if joint_rule=="shared_prototype_cosine" else probabilities + 2
    raw = scores.clone()
    tasks, invariant = {}, []
    for index, task in enumerate(TASKS):
        selected = (labels // 5) == index
        if task not in supported:
            tasks[task] = dict(accuracy=0.0, supported=False)
            joint_scores[:, :, 5 * index : 5 * (index + 1)] = -torch.inf
            raw[:, :, 5 * index : 5 * (index + 1)] = -torch.inf
            continue
        task_logits = scores[selected, :, 5 * index : 5 * (index + 1)]
        target = (labels[selected] % 5)[:, None]
        task_prob = task_logits.softmax(-1)
        error = (task_prob - task_prob[:, :1]).square().sum(-1).mean().item()
        invariant.append(error)
        tasks[task] = dict(
            accuracy=(task_logits.argmax(-1) == target).double().mean().item(),
            supported=True,
            invariance_error=error,
            max_logit_rotation_error=(task_logits - task_logits[:, :1]).abs().max().item(),
        )
    metrics = dict(
        task_a_accuracy=tasks["a"]["accuracy"],
        task_b_accuracy=tasks["b"]["accuracy"],
        mean_task_accuracy=statistics.mean([row["accuracy"] for row in tasks.values()]),
        joint_accuracy=(joint_scores.argmax(-1) == labels[:, None]).double().mean().item(),
        raw_joint_accuracy=(raw.argmax(-1) == labels[:, None]).double().mean().item(),
        mean_invariance_error=statistics.mean(invariant),
        tasks=tasks,
        examples=len(labels),
        joint_score_rule=joint_rule,
    )
    return metrics, dict(logits=scores, labels=labels)


def resources(model):
    # Exclude escnn's derived eval filter caches from persistent-state accounting.
    previous = model.training
    model.train()
    state_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
    model.train(previous)
    return dict(parameters=sum(p.numel() for p in model.parameters()), state_bytes=state_bytes)


@torch.inference_mode()
def prefix_equivariance(model, images, group_name="C4"):
    group = planar_group(group_name)
    reference = model.shared_features(images)
    batch, channels, height, width = reference.shape
    fields = channels // group.order
    error = 0.0
    for element, (_, transform) in enumerate(symmetry_actions(group_name)):
        expected = transform(reference).reshape(batch, fields, group.order, height, width)
        expected = expected.index_select(
            2, group.left_action_indices(element).to(images.device)
        ).reshape_as(reference)
        actual = model.shared_features(transform(images))
        relative = (
            actual - expected
        ).square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-12)
        error = max(error, relative.item())
    return error


def selected_replicates(config, replicates=None):
    selected = list(config["training"]["seeds"] if replicates is None else replicates)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select distinct replicate IDs")
    if set(selected) - set(config["training"]["seeds"]):
        raise ValueError("Selected replicate IDs are not declared in the config")
    return selected


def same_training_recipe(left, right):
    # Replicate selection is experiment bookkeeping, not a model hyperparameter.
    return {k: v for k, v in left.items() if k != "seeds"} == {
        k: v for k, v in right.items() if k != "seeds"
    }


def merge(config, source, output, root, device, replicates=None):
    training, settings = config["training"], config["merging"]
    group = planar_group(training.get("group", "C4"))
    replicates = selected_replicates(config, replicates)
    torch.set_num_threads(training["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, provenance = official()
    train_data, validation, split = training_data(root, training)
    if json.loads((source / "split_indices.json").read_text()) != split:
        raise ValueError("Training split differs from sources")
    required = max(settings["calibration_examples"], settings["recalibration_examples"])
    generator = torch.Generator().manual_seed(training["split_seed"] + 271828)
    labels = train_data.dataset.targets
    calibration = []
    for classes in TASKS.values():
        ids = [i for i in split["train"] if int(labels[i]) in classes]
        if len(ids) < (required + 1) // 2:
            raise ValueError("Insufficient task-balanced training calibration data")
        calibration.append(
            [ids[i] for i in torch.randperm(len(ids), generator=generator)[: (required + 1) // 2]]
        )
    indices = [value for pair in zip(*calibration) for value in pair][:required]
    if set(indices) & set(split["validation"]):
        raise AssertionError("Calibration leaks into validation")
    cal_loader = make_loader(
        Subset(train_data.dataset, indices), training, device, training["split_seed"]
    )
    val_loader = make_loader(validation, training, device, training["split_seed"])
    images = next(iter(cal_loader))[0][: settings["probe_examples"]].to(device)
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        config=config,
        selected_replicates=replicates,
        official=provenance,
        calibration_indices=indices,
        environment=environment_info(device),
        tasks=TASKS,
        source_dir=str(source.resolve()),
        score="same post-ReLU spatial samples; FP64 raw moments; scalar Pearson and field Pearson with orientation retained; denominator floor 1e-7",
        adapter="exported full tensors; original task readouts; U absorbed into first suffix Conv or decoded BEFORE group pooling",
        test_evaluated=False,
        comparison="official scalar matcher vs current custom group-aware matcher; custom-scalar and no-phase controls expose algorithm differences",
        implementation_sha256={
            str(p.relative_to(ROOT)): checkpoint_sha256(p)
            for p in (
                Path(__file__).resolve(),
                ROOT / "common/zipit_reference.py",
                ROOT / "experiments/mnist/zipit_eq.py",
                ROOT / "experiments/mnist/disjoint_tasks.py",
                ROOT / "experiments/mnist/data.py",
                ROOT / "experiments/mnist/run.py",
            )
        },
    )
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if (
            previous["config"] != config
            or previous.get("selected_replicates", previous["config"]["training"]["seeds"])
            != replicates
            or previous["implementation_sha256"] != protocol["implementation_sha256"]
        ):
            raise ValueError("Output contains a different protocol or implementation")
    write_json(protocol_path, protocol)
    results = []
    for replicate in replicates:
        seed_everything(replicate)
        directory = output / f"pair_{replicate}"
        directory.mkdir(exist_ok=True)
        native, source_records = [], []
        for task in TASKS:
            model, payload, digest = _load_endpoint(source, training, "eq", task, replicate, device)
            if not same_training_recipe(payload["config"], training):
                raise ValueError("Source config differs")
            if payload["model_seed"] != replicate + (10000 if task == "b" else 0):
                raise ValueError("Source initialization seed differs")
            native.append(model)
            source_records.append(
                dict(
                    task=task,
                    model_seed=payload["model_seed"],
                    sha256=digest,
                    selected_epoch=payload["epoch"],
                )
            )
        if source_records[0]["model_seed"] == source_records[1]["model_seed"]:
            raise AssertionError("Expected independent initialization seeds")
        representation_metadata(native[0])
        native_states = [canonical_state(model) for model in native]

        def clone_source(index):
            # R2Conv's eval filters can be non-leaf tensors; recreate from the
            # canonical persistent state instead of deep-copying those caches.
            model = build_task_model("eq", training["width_scale"], group.name)[0].to(device)
            model.load_state_dict(native_states[index], strict=True)
            return model.eval()

        tied = [expand_equivariant_model(model, True).to(device).eval() for model in native]
        scalar_sources = [
            expand_equivariant_model(model, False).to(device).eval() for model in native
        ]
        checks = {
            "source_hidden_equivariance": [hidden_equivariance(model, images) for model in native]
        }
        with torch.inference_mode():
            for index in range(2):
                for variant in (tied[index], scalar_sources[index]):
                    for _, action in symmetry_actions(group.name):
                        torch.testing.assert_close(
                            variant(action(images)),
                            native[index](action(images)),
                            atol=3e-5,
                            rtol=3e-4,
                        )
            checks["exact_source_exports"] = True
            for depth in settings["prefix_depths"]:
                # This oracle tests transport, not automatic greedy duplicate recovery.
                oracle = (
                    PrefixTaskMerge(
                        [tied[0], tied[0]], identity_maps(tied[0].fields, group.order), depth
                    )
                    .to(device)
                    .eval()
                )
                torch.testing.assert_close(
                    oracle(images),
                    torch.cat((native[0](images), native[0](images)), 1),
                    atol=3e-5,
                    rtol=3e-4,
                )
            checks["known_duplicate_transport"] = True
        start = time.perf_counter()
        moments = collect_statistics(
            tied,
            cal_loader,
            device,
            settings["calibration_examples"],
            settings["samples_per_batch"],
            group_name=group.name,
        )
        collection_seconds = time.perf_counter() - start
        torch.save(moments, directory / "activation_statistics.pt")
        native_cost = resources(SourcePair(native).eval())
        export_cost = resources(SourcePair(tied).eval())
        checks["official_automatic_duplicate_matching"] = automatic_duplicate_audit(
            moments, settings["alpha"], settings["betas"], group_name=group.name
        )
        checks["official_automatic_duplicate_all_passed"] = all(
            row["recovery_passed"] for row in checks["official_automatic_duplicate_matching"]
        )
        write_json(directory / "checks.json", checks)

        def record(
            name,
            candidate,
            *,
            supported=("a", "b"),
            method,
            depth=0,
            beta=None,
            match_seconds=0.0,
            reset_bn=True,
        ):
            path = directory / name
            path.mkdir(exist_ok=True)
            if (path / "complete.json").exists():
                row = json.loads((path / "metrics.json").read_text())
                if row["source_records"] != source_records:
                    raise ValueError("Source checkpoints changed since the saved result")
                results.append(row)
                return
            before = {
                key: parameter.detach().clone() for key, parameter in candidate.named_parameters()
            }
            if reset_bn:
                recalibrate_batch_norm(
                    candidate, cal_loader, device, settings["recalibration_examples"]
                )
            candidate.eval()
            if any(
                not torch.equal(parameter, before[key])
                for key, parameter in candidate.named_parameters()
            ):
                raise AssertionError("BN recalibration changed learned parameters")
            save_checkpoint(
                path / "model.pt",
                candidate,
                dict(
                    config=config,
                    method=method,
                    prefix_depth=depth,
                    beta=beta,
                    source_records=source_records,
                    batch_norm_policy="training_reset" if reset_bn else "original",
                ),
            )
            if method.startswith("source"):
                reloaded = TaskSource(
                    build_task_model("eq", training["width_scale"], group.name)[0].to(device),
                    method[-1],
                )
            elif method == "unmerged_pair":
                fresh = [
                    build_task_model("eq", training["width_scale"], group.name)[0].to(device)
                    for _ in range(2)
                ]
                reloaded = SourcePair(fresh)
            else:
                dummy = [
                    expand_equivariant_model(
                        build_task_model("eq", training["width_scale"], group.name)[0],
                        candidate.prefix.tied_batch_norm,
                    ).to(device)
                    for _ in range(2)
                ]
                reloaded = PrefixTaskMerge(
                    dummy, identity_maps(dummy[0].fields, group.order), depth
                ).to(device)
            reloaded.train()
            reloaded.load_state_dict(
                torch.load(path / "model.pt", map_location=device, weights_only=True)["state_dict"],
                strict=True,
            )
            reloaded.eval()
            with torch.inference_mode():
                torch.testing.assert_close(
                    reloaded(images), candidate(images), atol=3e-5, rtol=3e-4
                )
                reloaded.train().eval()
                torch.testing.assert_close(
                    reloaded(images), candidate(images), atol=3e-5, rtol=3e-4
                )
            metrics, predictions = evaluate(
                reloaded, val_loader, device, supported, group_name=group.name
            )
            if method in ("group_aware", "phase_blind_fields", "weight_average"):
                if max(row["max_logit_rotation_error"] for row in metrics["tasks"].values()) > 1e-3:
                    raise AssertionError("Equivariant candidate failed the model rotation check")
            result = dict(
                replicate=replicate,
                candidate=name,
                method=method,
                source_records=source_records,
                batch_norm_policy="training_reset" if reset_bn else "original",
                prefix_depth=depth,
                beta=beta,
                **metrics,
                **resources(reloaded),
                native_pair_resources=native_cost,
                expanded_pair_resources=export_cost,
                expanded_pair_parameter_fraction=resources(reloaded)["parameters"]
                / export_cost["parameters"],
                calibration_examples=settings["calibration_examples"] if method in METHODS else 0,
                recalibration_examples=settings["recalibration_examples"] if reset_bn else 0,
                match_seconds=match_seconds,
                collection_seconds=collection_seconds,
                reload_and_bn_parameter_checks=True,
                official_automatic_duplicate_all_passed=checks[
                    "official_automatic_duplicate_all_passed"
                ],
                canonical_regular_prefix_relative_rms=(
                    prefix_equivariance(reloaded, images, group.name)
                    if isinstance(reloaded, PrefixTaskMerge)
                    else None
                ),
            )
            torch.save(predictions, path / "predictions.pt")
            write_json(path / "metrics.json", result)
            write_json(path / "complete.json", dict(passed=True))
            results.append(result)
            print(
                f"{name}: A={metrics['task_a_accuracy']:.2%} B={metrics['task_b_accuracy']:.2%} mean={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}",
                flush=True,
            )

        # Missing source task heads are unsupported (zero accuracy), not arbitrary
        # relabellings of the other task's five output coordinates.
        record(
            "source_a_original",
            TaskSource(clone_source(0), "a"),
            supported=("a",),
            method="source_a",
            reset_bn=False,
        )
        record(
            "source_b_original",
            TaskSource(clone_source(1), "b"),
            supported=("b",),
            method="source_b",
            reset_bn=False,
        )
        record(
            "unmerged_pair_original",
            SourcePair([clone_source(0), clone_source(1)]),
            method="unmerged_pair",
            reset_bn=False,
        )
        record(
            "source_a",
            TaskSource(clone_source(0), "a"),
            supported=("a",),
            method="source_a",
        )
        record(
            "source_b",
            TaskSource(clone_source(1), "b"),
            supported=("b",),
            method="source_b",
        )
        record(
            "unmerged_pair", SourcePair([clone_source(0), clone_source(1)]), method="unmerged_pair"
        )
        average = PrefixTaskMerge(tied, identity_maps(tied[0].fields, group.order), 6).to(device)
        record("weight_average", average, method="weight_average", depth=6)
        for beta in settings["betas"]:
            for method in METHODS:
                start = time.perf_counter()
                maps = make_maps(moments, method, settings["alpha"], beta, group.name)
                seconds = time.perf_counter() - start
                checks[f"{method}_beta{beta}"] = map_checks(
                    maps,
                    tied[0].fields,
                    method in ("group_aware", "phase_blind_fields"),
                    group.name,
                )
                torch.save(
                    [
                        dict(
                            merge=channel_map(m).merge,
                            unmerge=channel_map(m).unmerge,
                            metadata=m.metadata,
                        )
                        for m in maps
                    ],
                    directory / f"{method}_beta{beta}_maps.pt",
                )
                for depth in settings["prefix_depths"]:
                    candidate = PrefixTaskMerge(
                        scalar_sources if "scalar" in method else tied, maps, depth
                    ).to(device)
                    record(
                        f"{method}_beta{beta}_depth{depth}",
                        candidate,
                        method=method,
                        depth=depth,
                        beta=beta,
                        match_seconds=seconds,
                    )
        write_json(directory / "checks.json", checks)
        write_json(directory / "sources.json", source_records)
    write_json(output / "results.json", results)
    columns = [
        "replicate",
        "candidate",
        "method",
        "batch_norm_policy",
        "prefix_depth",
        "beta",
        "task_a_accuracy",
        "task_b_accuracy",
        "mean_task_accuracy",
        "joint_accuracy",
        "raw_joint_accuracy",
        "mean_invariance_error",
        "canonical_regular_prefix_relative_rms",
        "parameters",
        "expanded_pair_parameter_fraction",
        "state_bytes",
        "match_seconds",
    ]
    with (output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    lines = [
        f"# Separate-task {group.name} CNN comparison",
        "",
        "Validation only. Each source has a five-class head; an unsupported task is recorded as zero, with no arbitrary output relabelling. Joint accuracy uses the official per-head softmax convention. Original source controls are labelled *_original; all other rows use the same training-only BN reset. One replicate is not a seed robustness estimate.",
        "",
        "| Pair | Method | Shared convolutions | Beta | Task A | Task B | Task mean | Joint | Invariance MSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['replicate']} | {row['candidate']} | {row['prefix_depth']}/6 | {row['beta']} | {100*row['task_a_accuracy']:.2f}% | {100*row['task_b_accuracy']:.2f}% | {100*row['mean_task_accuracy']:.2f}% | {100*row['joint_accuracy']:.2f}% | {row['mean_invariance_error']:.2e} |"
        )
    lines += [
        "",
        "The official-scalar row uses unchanged upstream matching, not the full upstream graph runner. Current group-aware matching has different greedy bookkeeping; custom-scalar and no-phase controls are included. Candidates store persistent expanded filters, not native steerable coefficients. Count dense export storage separately from native source storage; sharing does not imply a smaller artifact than two native escnn checkpoints. Task readouts stay separate. All prefix convolutions are physically shared; suffixes are retained only after the listed depth. No map is approximated through group max-pooling.",
        "",
    ]
    for replicate in replicates:
        audit = json.loads((output / f"pair_{replicate}/checks.json").read_text())[
            "official_automatic_duplicate_matching"
        ]
        passed = sum(row["recovery_passed"] for row in audit)
        lines.append(
            f"Official automatic duplicate reconstruction for pair {replicate}: {passed}/{len(audit)} interface/source/beta fixtures passed (relative RMS < 2e-5). This is separate from the passed known-copy transport control. Failed automatic cases remain diagnostics; the matcher/scores are not silently changed."
        )
    (output / "report.md").write_text("\n".join(lines))
    write_json(output / "complete.json", dict(rows=len(results), test_evaluated=False))


def summarize(input_dirs, output, expected_replicates):
    """Aggregate independent pairs, keeping the exploratory pair identifiable."""
    rows, manifests, seen, sources = [], [], set(), set()
    reference, coverage, dependencies = None, None, None
    for directory in input_dirs:
        directory = directory.resolve()
        if directory == output.resolve():
            raise ValueError("Summary output must differ from every input")
        completed = json.loads((directory / "complete.json").read_text())
        protocol = json.loads((directory / "protocol.json").read_text())
        values = json.loads((directory / "results.json").read_text())
        recipe = dict(
            training={
                key: value
                for key, value in protocol["config"]["training"].items()
                if key != "seeds"
            },
            merging=protocol["config"]["merging"],
            calibration_indices=protocol["calibration_indices"],
            official=protocol["official"],
        )
        hashes = {
            key: value
            for key, value in protocol["implementation_sha256"].items()
            if key != "experiments/mnist/task_study.py"
        }
        if reference is None:
            reference, dependencies = recipe, hashes
        if recipe != reference or hashes != dependencies or completed["rows"] != len(values):
            raise ValueError("Inputs have different protocols, dependencies or incomplete results")
        if completed["test_evaluated"] or protocol["test_evaluated"]:
            raise ValueError("This summary is for validation-only comparisons")
        for replicate in sorted({row["replicate"] for row in values}):
            if replicate in seen:
                raise ValueError(f"Replicate {replicate} is included more than once")
            seen.add(replicate)
            pair_rows = [row for row in values if row["replicate"] == replicate]
            candidates = [row["candidate"] for row in pair_rows]
            if len(set(candidates)) != len(candidates):
                raise ValueError("Duplicate candidate within a pair")
            if coverage is None:
                coverage = set(candidates)
            if set(candidates) != coverage:
                raise ValueError("Candidate coverage differs between pairs")
            source_records = pair_rows[0]["source_records"]
            if any(row["source_records"] != source_records for row in pair_rows):
                raise ValueError("Candidates within a pair use different sources")
            for source in source_records:
                if source["model_seed"] != replicate + (10000 if source["task"] == "b" else 0):
                    raise ValueError("Unexpected initialization seed")
                identity = source["sha256"]
                if identity in sources:
                    raise ValueError("A source checkpoint is reused between pairs")
                sources.add(identity)
        rows.extend(values)
        manifests.append(
            dict(
                directory=str(directory),
                protocol_sha256=checkpoint_sha256(directory / "protocol.json"),
                results_sha256=checkpoint_sha256(directory / "results.json"),
                implementation_sha256=protocol["implementation_sha256"],
            )
        )
    if seen != set(expected_replicates):
        raise ValueError(f"Expected pairs {expected_replicates}, found {sorted(seen)}")
    pilot_pair = 0 if reference["training"].get("dataset", "mnist") == "mnist" else None
    metrics = (
        "task_a_accuracy",
        "task_b_accuracy",
        "mean_task_accuracy",
        "joint_accuracy",
        "mean_invariance_error",
    )

    def moments(values):
        return dict(
            mean=statistics.mean(values),
            sd=statistics.stdev(values) if len(values) > 1 else None,
            n=len(values),
        )

    grouped = []
    for candidate in sorted(coverage):
        group = sorted(
            (row for row in rows if row["candidate"] == candidate), key=lambda row: row["replicate"]
        )
        fresh = [row for row in group if row["replicate"] != pilot_pair]
        grouped.append(
            dict(
                candidate=candidate,
                method=group[0]["method"],
                beta=group[0]["beta"],
                prefix_depth=group[0]["prefix_depth"],
                batch_norm_policy=group[0]["batch_norm_policy"],
                metrics={key: moments([row[key] for row in group]) for key in metrics},
                new_pairs_only=(
                    {key: moments([row[key] for row in fresh]) for key in metrics} if fresh else {}
                ),
            )
        )
    lookup = {(row["replicate"], row["candidate"]): row for row in rows}
    paired = []
    for beta in reference["merging"]["betas"]:
        for depth in reference["merging"]["prefix_depths"]:
            for baseline in ("official_scalar", "phase_blind_fields"):
                values = []
                for replicate in sorted(seen):
                    a = lookup[replicate, f"group_aware_beta{beta}_depth{depth}"]
                    b = lookup[replicate, f"{baseline}_beta{beta}_depth{depth}"]
                    values.append(
                        dict(
                            replicate=replicate,
                            task_mean_delta_pp=100
                            * (a["mean_task_accuracy"] - b["mean_task_accuracy"]),
                            joint_delta_pp=100 * (a["joint_accuracy"] - b["joint_accuracy"]),
                        )
                    )
                fresh = [row for row in values if row["replicate"] != pilot_pair]
                paired.append(
                    dict(
                        baseline=baseline,
                        beta=beta,
                        prefix_depth=depth,
                        pairs=values,
                        task_mean_delta_pp=moments([row["task_mean_delta_pp"] for row in values]),
                        joint_delta_pp=moments([row["joint_delta_pp"] for row in values]),
                        new_pairs_task_mean_delta_pp=(
                            moments([row["task_mean_delta_pp"] for row in fresh]) if fresh else None
                        ),
                        wins=sum(row["task_mean_delta_pp"] > 0 for row in values),
                    )
                )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "results.json", rows)
    write_json(output / "summary.json", grouped)
    write_json(output / "paired_differences.json", paired)
    write_json(
        output / "summary_protocol.json",
        dict(
            inputs=manifests,
            replicates=sorted(seen),
            independent_source_checkpoints=len(sources),
            recipe=reference,
            uncertainty="sample SD over source pairs on the same fixed data split",
            pilot_pair=pilot_pair,
            pilot_note=(
                "pair zero motivated replication; also report pairs 1..4 separately"
                if pilot_pair is not None
                else "all pairs use frozen rules from prior MNIST development"
            ),
            implementation_note="runner extended for seed selection and aggregation; input runner hashes retained; merge operators unchanged",
        ),
    )
    columns = ["replicate", "candidate", "method", "beta", "prefix_depth", *metrics]
    with (output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    flat = []
    lines = [
        f"# Separate-task {reference['training'].get('group', 'C4')} CNN seed replication",
        "",
        f"{len(seen)} non-overlapping source pairs ({len(sources)} checkpoints). Values are validation means +/- sample SD across pairs, on a fixed split. "
        + (
            "Pair 0 is the original exploratory pair; pairs 1..4 are new replications. "
            if pilot_pair is not None
            else "All pairs use matching rules frozen on prior MNIST experiments. "
        )
        + "No test evaluation or merging hyperparameter retuning.",
        "",
        "| Candidate | Task A | Task B | Task mean | Joint |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in grouped:
        numeric = dict(
            candidate=row["candidate"],
            method=row["method"],
            beta=row["beta"],
            prefix_depth=row["prefix_depth"],
        )
        for key in metrics:
            numeric[f"{key}_mean"] = row["metrics"][key]["mean"]
            numeric[f"{key}_sd"] = row["metrics"][key]["sd"]
        flat.append(numeric)
        values = [
            (
                f"{100*row['metrics'][key]['mean']:.2f} +/- {100*row['metrics'][key]['sd']:.2f}%"
                if row["metrics"][key]["sd"] is not None
                else f"{100*row['metrics'][key]['mean']:.2f}%"
            )
            for key in metrics[:4]
        ]
        lines.append(f"| {row['candidate']} | " + " | ".join(values) + " |")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines += [
        "",
        "## Paired group-aware advantage",
        "",
        "Positive differences favor group-aware merging. SD is over paired differences, not the separate method SDs.",
        "",
        "| Baseline | Beta | Shared convolutions | Mean difference (pp) | Wins | New-pair-only mean difference (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in paired:
        delta, fresh = row["task_mean_delta_pp"], row["new_pairs_task_mean_delta_pp"]
        spread = f" +/- {delta['sd']:.2f}" if delta["sd"] is not None else ""
        new_value = f"{fresh['mean']:+.2f}" if fresh else "n/a"
        lines.append(
            f"| {row['baseline']} | {row['beta']} | {row['prefix_depth']}/6 | {delta['mean']:+.2f}{spread} | {row['wins']}/{len(seen)} | {new_value} |"
        )
    lines += [
        "",
        "Original missing task heads score zero by construction. Joint accuracy uses per-head softmax. All candidate checkpoints use persistent expanded filters; native checkpoint compression and latency gains are not established. Check each input report for automatic duplicate-recovery diagnostics. All raw input reports/checkpoints and their provenance remain unchanged.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(
        output / "complete.json", dict(pairs=len(seen), rows=len(rows), test_evaluated=False)
    )
    print(f"Saved {len(rows)} results for {len(seen)} pairs to {output}", flush=True)


def benchmark(
    config,
    study_root,
    output,
    root,
    device,
    replicates,
    batch_sizes=(1, 64),
    flops_only=False,
    warmup=10,
    iterations=50,
    rounds=3,
):
    """Measure saved Fashion-style study artifacts without fitting or recalibration."""
    from common.runtime import inference_flops, inference_latency
    from experiments.mnist.orbit_merging import load_orbit_maps, mixed_orbit_prefix

    if output.exists():
        raise FileExistsError(f"Choose a fresh benchmark directory: {output}")
    if not batch_sizes or min(batch_sizes) < 1 or len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("Need distinct positive batch sizes")
    if not flops_only and device.type != "cuda":
        raise ValueError("Use --flops-only on CPU; latency comparison requires one GPU")
    output.mkdir(parents=True)
    training = config["training"]
    torch.set_num_threads(training["threads"])
    seed_everything(training["split_seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, validation, _ = training_data(root, training)
    images = torch.stack([validation[i][0] for i in range(max(4, max(batch_sizes)))]).to(device)
    protocol = dict(
        config=config,
        selected_replicates=replicates,
        batch_sizes=list(batch_sizes),
        flops_only=flops_only,
        warmup=warmup,
        iterations=iterations,
        rounds=rounds,
        dtype="float32",
        tf32=False,
        torch_compile=False,
        input="GPU-resident validation images; no transfers, augmentation or dataloading in timing",
        flops="convolution and matmul only, including convolution-based antialiased pooling; multiply-add=2; excludes BN, activations, reductions, copies and indexing",
        latency="median over synchronized wall-time rounds; CUDA event timing also retained; includes all model operations",
        workloads={
            "joint": "both task heads on the same image",
            "a": "known task A only",
            "b": "known task B only",
        },
        environment=environment_info(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        files_sha256={},
        candidate_order={},
    )
    rows = []

    def load(model, checkpoint):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["config"] != config:
            raise ValueError(f"Checkpoint configuration differs: {checkpoint}")
        model.train()
        model.load_state_dict(payload["state_dict"], strict=True)
        protocol["files_sha256"][str(checkpoint.resolve())] = checkpoint_sha256(checkpoint)
        return model.to(device).eval()

    for pair in replicates:
        baseline = study_root / "merging" / f"pair_{pair}"
        directory = baseline / f"pair_{pair}"
        reconstruction = study_root / "reconstruction" / f"pair_{pair}"
        for completed in (baseline, reconstruction):
            if not (completed / "complete.json").exists():
                raise ValueError(f"Incomplete comparison: {completed}")
        baseline_rows = json.loads((baseline / "results.json").read_text())
        orbit_rows = json.loads((reconstruction / "results.json").read_text())
        orbit_maps = load_orbit_maps(reconstruction / "maps.pt")
        reference = next(r for r in baseline_rows if r["candidate"] == "unmerged_pair")
        native = load(
            SourcePair(
                [
                    build_task_model("eq", training["width_scale"], training.get("group", "C4"))[0]
                    for _ in range(2)
                ]
            ),
            directory / "unmerged_pair/model.pt",
        )
        expanded = SourcePair(
            [expand_equivariant_model(m, True).to(device).eval() for m in native.sources]
        ).eval()
        scalar = [expand_equivariant_model(m, False).to(device).eval() for m in native.sources]

        def models():
            prediction = directory / "unmerged_pair/predictions.pt"
            yield "native_sources", 0, native, reference, prediction
            yield "expanded_sources", 0, expanded, reference, prediction
            for depth in config["merging"]["prefix_depths"]:
                row = next(
                    r
                    for r in baseline_rows
                    if r["candidate"] == f"official_scalar_beta1.0_depth{depth}"
                )
                stored = load_orbit_maps(directory / "official_scalar_beta1.0_maps.pt")
                maps = [ZipMap(m["merge"], m["unmerge"], m["metadata"]) for m in stored]
                path = directory / row["candidate"]
                yield "official_scalar", depth, load(
                    PrefixTaskMerge(scalar, maps, depth), path / "model.pt"
                ), row, path / "predictions.pt"
                for method in ("orbit_ward_regular", "orbit_ward_mixed"):
                    row = next(
                        r
                        for r in orbit_rows
                        if r["method"] == method and r["prefix_depth"] == depth
                    )
                    maps = [
                        ZipMap(m["merge"], m["unmerge"], m["metadata"]) for m in orbit_maps[method]
                    ]
                    model = load(
                        mixed_orbit_prefix(scalar, maps, depth),
                        reconstruction / f"{row['label']}.pt",
                    )
                    yield method, depth, model, row, reconstruction / f"{row['label']}_predictions.pt"

        candidates = list(models())
        order = torch.randperm(
            len(candidates), generator=torch.Generator().manual_seed(training["split_seed"] + pair)
        ).tolist()
        protocol["candidate_order"][str(pair)] = [
            [candidates[i][0], candidates[i][1]] for i in order
        ]
        for candidate_index in order:
            method, depth, model, metrics, prediction = candidates[candidate_index]
            expected = torch.load(prediction, map_location=device, weights_only=True)["logits"][
                :4, 0
            ]
            with torch.inference_mode():
                actual = model(images[:4])
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
                for task in ("a", "b"):
                    index = 0 if task == "a" else 5
                    torch.testing.assert_close(
                        model(images[:4], task=task), actual[:, index : index + 5]
                    )
            cost = resources(model)
            for task in (None, "a", "b"):
                forward = lambda x, model=model, task=task: model(x, task=task)
                for size in batch_sizes:
                    operations = inference_flops(forward, images[:size])
                    timing = (
                        {}
                        if flops_only
                        else inference_latency(forward, images[:size], warmup, iterations, rounds)
                    )
                    rows.append(
                        dict(
                            replicate=pair,
                            method=method,
                            prefix_depth=depth,
                            workload=task or "joint",
                            batch_size=size,
                            flops_per_image=operations["total"] / size,
                            flop_operator_counts=operations["by_operator"],
                            mean_task_accuracy=metrics["mean_task_accuracy"],
                            joint_accuracy=metrics["joint_accuracy"],
                            prediction_check=True,
                            **cost,
                            **timing,
                        )
                    )
            write_json(output / "results.json", rows)
            write_json(output / "protocol.json", protocol)
            print(f"Profiled pair={pair} {method} depth={depth}", flush=True)
    write_json(output / "protocol.json", protocol)
    lines = [
        "# Inference cost of saved merged CNNs",
        "",
        "Conv/matmul MFLOPs count multiply-add as two. Latency includes normalization, pooling, indexing and copies; resident-input FP32 eager inference. Each model uses the median across timing rounds; the table averages those values across source pairs. Joint computes both heads; known-task workloads route only one suffix/source.",
        "",
        "| Workload | Batch | Method | Shared convs | MFLOPs/image | FLOP saving vs native | Mean batch latency (ms) | Speedup vs native |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for task in ("joint", "a", "b"):
        for size in batch_sizes:
            selected = [r for r in rows if r["workload"] == task and r["batch_size"] == size]
            reference = [r for r in selected if r["method"] == "native_sources"]
            reference_flops = statistics.mean(r["flops_per_image"] for r in reference)
            reference_time = (
                statistics.mean(r["wall_ms"] for r in reference) if not flops_only else None
            )
            for method, depth in dict.fromkeys((r["method"], r["prefix_depth"]) for r in selected):
                group = [
                    r for r in selected if r["method"] == method and r["prefix_depth"] == depth
                ]
                flops = statistics.mean(r["flops_per_image"] for r in group)
                latency = statistics.mean(r["wall_ms"] for r in group) if not flops_only else None
                timed = (
                    f"{latency:.4f} | {reference_time/latency:.3f}x"
                    if latency is not None
                    else "pending | pending"
                )
                lines.append(
                    f"| {task} | {size} | {method} | {depth}/6 | {flops/1e6:.4f} | {100*(1-flops/reference_flops):.2f}% | {timed} |"
                )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    write_json(
        output / "complete.json", dict(rows=len(rows), pairs=len(replicates), flops_only=flops_only)
    )


def load_config(path):
    config = json.loads(path.read_text())
    if set(config) != {"training", "merging"}:
        raise ValueError("Expected training and merging sections")
    validate_config(config["training"])
    if config["training"].get("group") not in ("C4", "D4") or config["training"]["models"] != [
        "eq"
    ]:
        raise ValueError("This task study currently requires the C4/D4 EQ architecture")
    settings = config["merging"]
    if set(settings) != {
        "prefix_depths",
        "alpha",
        "betas",
        "calibration_examples",
        "recalibration_examples",
        "samples_per_batch",
        "probe_examples",
    }:
        raise ValueError("Unexpected merging settings")
    if not settings["prefix_depths"] or any(
        depth not in range(1, 7) for depth in settings["prefix_depths"]
    ):
        raise ValueError("Prefix depths must be 1..6")
    if (
        not 0 < settings["alpha"] <= 1
        or not settings["betas"]
        or any(not 0 <= beta <= 1 for beta in settings["betas"])
    ):
        raise ValueError("Invalid matcher hyperparameters")
    for key in (
        "calibration_examples",
        "recalibration_examples",
        "samples_per_batch",
        "probe_examples",
    ):
        if not isinstance(settings[key], int) or settings[key] < 2:
            raise ValueError(f"{key} must be an integer >= 2")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "train",
            "merge",
            "summarize",
            "diagnose",
            "benchmark",
            "audit-maps",
            "fit-pair",
            "summarize-fitted",
            "smoke",
        ),
    )
    parser.add_argument("--study-root", type=Path, help="completed study root for benchmarking")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--flops-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task", choices=("a", "b"))
    parser.add_argument(
        "--orbit-replication",
        action="store_true",
        help="evaluate the selected frozen Ward variants at shared-prefix depths",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        nargs="+",
        help="run only these configured replicate IDs, preserving the full config",
    )
    parser.add_argument(
        "--orbit-depths", type=int, nargs="+", help="shared prefix depths for orbit replication"
    )
    parser.add_argument(
        "--orbit-reference", type=Path, help="reuse frozen maps from a completed orbit run"
    )
    parser.add_argument(
        "--ward-methods",
        nargs="+",
        choices=(
            "ward_scalar",
            "orbit_ward_regular",
            "orbit_ward_mixed",
            "orbit_fit_half",
            "orbit_fit_full",
        ),
        help="Ward variants to evaluate; defaults to the two group-aware variants",
    )
    parser.add_argument(
        "--baseline-dir", type=Path, help="completed scalar/whole-field comparison for diagnose"
    )
    parser.add_argument(
        "--input-dirs", type=Path, nargs="+", help="completed comparison directories to aggregate"
    )
    parser.add_argument(
        "--orbit-input-dirs", type=Path, nargs="+", help="include frozen reconstruction comparisons"
    )
    parser.add_argument(
        "--scalar-input-dirs",
        type=Path,
        nargs="+",
        help="separate scalar-Ward controls on already completed pairs",
    )
    parser.add_argument(
        "--confirmatory-replicates",
        type=int,
        nargs="+",
        help="prespecified new cohort to report separately",
    )
    parser.add_argument(
        "--source-dir", type=Path, default=ROOT / "results/stage1/disjoint_c4/sources"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/stage1/disjoint_c4/merging"
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    replicates = selected_replicates(config, args.replicates)
    if args.command == "summarize-fitted":
        if args.study_root is None:
            parser.error("summarize-fitted requires --study-root")
        from experiments.mnist.orbit_merging import summarize_fitted_maps

        directories = args.input_dirs or [
            args.study_root / "fitted_maps" / f"pair_{r}" for r in replicates
        ]
        summarize_fitted_maps(config, args.study_root, directories, args.output_dir, replicates)
        return
    if args.command == "fit-pair":
        if args.study_root is None or len(replicates) != 1:
            parser.error("fit-pair requires --study-root and one --replicates ID")
        from experiments.mnist.orbit_merging import diagnose, fitted_pair_inputs

        baseline, reference = fitted_pair_inputs(args.study_root, replicates[0])
        diagnose(
            config,
            args.study_root / "sources",
            baseline,
            args.output_dir,
            args.data_root,
            select_device(args.device),
            replicates[0],
            replication=True,
            depths=[2],
            reference=reference,
            ward_methods=["orbit_ward_mixed", "orbit_fit_half", "orbit_fit_full"],
        )
        return
    if args.command == "audit-maps":
        if args.study_root is None:
            parser.error("audit-maps requires --study-root")
        from experiments.mnist.orbit_merging import audit_saved_maps

        torch.set_num_threads(2)
        audit_saved_maps(args.study_root, args.output_dir, config["training"]["group"], replicates)
        return
    if args.command == "smoke":
        if args.output_dir.exists():
            raise FileExistsError(f"Choose a fresh smoke directory: {args.output_dir}")
        config = copy.deepcopy(config)
        config["training"].update(
            seeds=[0], epochs=1, train_limit=200, validation_limit=100, num_workers=0
        )
        config["merging"].update(
            calibration_examples=40,
            recalibration_examples=80,
            samples_per_batch=20,
            probe_examples=4,
        )
        output, device = args.output_dir, select_device(args.device)
        output.mkdir(parents=True)
        write_json(output / "config.json", config)
        for task in ("a", "b"):
            train_endpoints(
                config["training"], args.data_root, output / "sources", device, "eq", task, [0]
            )
        merge(config, output / "sources", output / "merging", args.data_root, device, [0])
        from experiments.mnist.orbit_merging import diagnose, summarize_comparison

        diagnose(
            config,
            output / "sources",
            output / "merging",
            output / "reconstruction",
            args.data_root,
            device,
            0,
            replication=True,
            depths=[2, 4, 6],
            ward_methods=args.ward_methods,
        )
        summarize([output / "merging"], output / "summary", [0])
        summarize_comparison(output / "summary", [output / "reconstruction"])
        write_json(
            output / "complete.json",
            dict(
                execution_passed=True,
                automatic_duplicate_audit="see merging/pair_0/checks.json; not implied by completion",
            ),
        )
        return
    if args.command == "benchmark":
        if args.study_root is None:
            parser.error("benchmark requires --study-root")
        benchmark(
            config,
            args.study_root,
            args.output_dir,
            args.data_root,
            select_device(args.device),
            replicates,
            args.batch_sizes,
            args.flops_only,
            args.warmup,
            args.iterations,
            args.rounds,
        )
        return
    if args.command == "diagnose":
        if len(replicates) != 1:
            parser.error("diagnose requires exactly one --replicates ID")
        from experiments.mnist.orbit_merging import diagnose

        baseline = args.baseline_dir or (
            args.source_dir.parent / "merging"
            if replicates[0] == 0
            else args.source_dir.parent / "merging_5pairs/pair_runs" / f"pair_{replicates[0]}"
        )
        diagnose(
            config,
            args.source_dir,
            baseline,
            args.output_dir,
            args.data_root,
            select_device(args.device),
            replicates[0],
            replication=args.orbit_replication,
            depths=args.orbit_depths,
            reference=args.orbit_reference,
            ward_methods=args.ward_methods,
        )
        return
    if args.command == "summarize":
        if not args.input_dirs:
            parser.error("summarize requires --input-dirs")
        summarize(args.input_dirs, args.output_dir, replicates)
        if args.orbit_input_dirs:
            from experiments.mnist.orbit_merging import summarize_comparison

            summarize_comparison(
                args.output_dir,
                args.orbit_input_dirs,
                scalar_dirs=args.scalar_input_dirs or (),
                confirmatory_replicates=args.confirmatory_replicates or (),
            )
        return
    device = select_device(args.device)
    if args.command == "train":
        if args.task is None:
            parser.error("train requires --task a or b")
        train_endpoints(
            config["training"],
            args.data_root,
            args.source_dir,
            device,
            "eq",
            args.task,
            replicates,
        )
    else:
        merge(config, args.source_dir, args.output_dir, args.data_root, device, replicates)


if __name__ == "__main__":
    main()

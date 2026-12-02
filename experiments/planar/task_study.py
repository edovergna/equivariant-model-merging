"""Separate-task finite-group CNN study with shared convolution prefixes and original heads.

The scalar control uses the pinned official matcher and an explicit exported
tensor-model adapter. No arbitrary channel map is pushed through group max-pooling.
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import statistics

import torch
from torch import nn

from common.runtime import write_json
from common.zipit_reference import official
from experiments.planar.data import training_data
from experiments.planar.disjoint_tasks import TASKS, _load_endpoint
from experiments.planar.finite_group import planar_group
from training.planar.runtime import checkpoint_sha256, symmetry_actions, validate_config
from merging.planar.zipit import ZipMap, _merge_weight, match_zipit
from experiments.planar.zipit_eq import RegularZipMap, match_regular_zipit

ROOT = Path(__file__).resolve().parents[2]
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
            if key != "experiments/planar/task_study.py"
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
                else "all pairs use the same frozen matching rules"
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
            else "All pairs use the same frozen matching rules. "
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

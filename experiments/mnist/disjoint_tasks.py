"""Class-disjoint MNIST/Fashion-MNIST merging with two retained task heads."""
from __future__ import annotations

import copy
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, Dataset, Subset

from common.engine import classification_optimizer, epoch_learning_rate, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, write_json
from experiments.mnist.data import augmentation_for_group, training_data
from experiments.mnist.finite_group import planar_group
from experiments.mnist.models import build_model, count_parameters
from experiments.mnist.run import (checkpoint_sha256, make_loader, symmetry_actions,
                                    validate_config)
from experiments.mnist.zipit import (collect_correlations, match_zipit,
                                     merge_state_dicts, recalibrate_batch_norm)
from experiments.mnist.zipit_eq import (RegularZipMap, collect_regular_correlations,
                                        expand_equivariant_model,
                                        match_regular_zipit, merge_expanded_models)


TASKS = {"a": (0, 1, 2, 3, 4), "b": (5, 6, 7, 8, 9)}


class RemappedTaskDataset(Dataset):
    """A subset containing only one task's classes, relabelled to ``0..4``."""

    def __init__(self, subset, classes):
        if tuple(classes) not in TASKS.values():
            raise ValueError(f"Unsupported task classes: {classes}")
        self.dataset = subset.dataset
        source_indices = torch.as_tensor(subset.indices, dtype=torch.long)
        labels = self.dataset.targets.index_select(0, source_indices)
        selected = torch.zeros(len(labels), dtype=torch.bool)
        for label in classes:
            selected |= labels == label
        self.indices = source_indices[selected].tolist()
        self.offset = min(classes)
        self.classes = tuple(classes)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return image, int(label) - self.offset


class MultiHeadMergedModel(nn.Module):
    """A merged backbone with the two original tasks' transformed heads."""

    def __init__(self, model, heads):
        super().__init__()
        if set(heads) != set(TASKS):
            raise ValueError("Expected heads for tasks a and b")
        self.backbone = model
        self.backbone.fully_net[3] = nn.Identity()
        self.heads = nn.ModuleDict(heads)

    def forward(self, images, task="a"):
        return self.heads[task](self.backbone(images))


def build_task_model(family, width_scale=1.0, group="C4"):
    model, architecture = build_model(family, width_scale, group)
    model.fully_net[3] = nn.Linear(64, 5)
    architecture = dict(architecture, output_classes=5,
                        trainable_parameters=count_parameters(model))
    model.train()
    return model, architecture


def task_datasets(root, config, download=False, augment=False):
    training, validation, split = training_data(root, config, download, augment=augment)
    return ({task: RemappedTaskDataset(training, classes)
             for task, classes in TASKS.items()},
            {task: RemappedTaskDataset(validation, classes)
             for task, classes in TASKS.items()}, split)


@torch.inference_mode()
def evaluate_task(model, loader, device, actions, task=None):
    previous = model.training
    model.eval()
    losses = [0.0] * len(actions)
    correct = [0] * len(actions)
    invariance_sum, max_logit_error, count = 0.0, 0.0, 0
    try:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            reference_logits = reference_probability = None
            for index, (_, action) in enumerate(actions):
                logits = model(action(images)) if task is None else model(action(images), task)
                losses[index] += F.cross_entropy(logits, labels, reduction="sum").item()
                correct[index] += (logits.argmax(-1) == labels).sum().item()
                probability = logits.softmax(-1)
                if reference_logits is None:
                    reference_logits, reference_probability = logits, probability
                invariance_sum += (probability - reference_probability).square().sum().item()
                max_logit_error = max(
                    max_logit_error, (logits - reference_logits).abs().max().item())
            count += len(labels)
    finally:
        model.train(previous)
    if count == 0:
        raise ValueError("Empty task evaluation set")
    return dict(
        cross_entropy=sum(losses) / (count * len(actions)),
        accuracy=sum(correct) / (count * len(actions)),
        invariance_error=invariance_sum / (count * len(actions)),
        max_logit_rotation_error=max_logit_error,
        examples=count,
        by_action={name: {"cross_entropy": losses[index] / count,
                          "accuracy": correct[index] / count}
                   for index, (name, _) in enumerate(actions)},
    )


def _protocol(config):
    dataset = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "cifar10": "CIFAR-10"}[
        config.get("dataset", "mnist")]
    return dict(kind=f"class-disjoint multi-head {dataset}", tasks={
        task: list(classes) for task, classes in TASKS.items()},
        task_identity_at_evaluation=True,
        calibration_labels_used=False,
        independent_task_initializations=True,
        task_b_seed_offset=10000,
        config={key: value for key, value in config.items()
                if key not in ("models", "seeds")},
    )


def train_endpoints(config, root, output, device, family, task, seeds,
                    download=False, model_factory=None):
    validate_config(config)
    if model_factory is None and config.get("dataset") == "cifar10":
        raise ValueError("CIFAR-10 requires the explicit residual model factory")
    model_factory = build_task_model if model_factory is None else model_factory
    if family not in ("cnn", "eq") or task not in TASKS:
        raise ValueError("family must be cnn/eq and task must be a/b")
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Need distinct replicate seeds")
    torch.set_num_threads(config["threads"])
    train_sets, validation_sets, split = task_datasets(root, config, download, augment=True)
    actions = symmetry_actions(config.get("group", "C4"))
    augmentation = augmentation_for_group(config.get("group", "C4"))
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    protocol = _protocol(config)
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory contains a different disjoint-task protocol")
    write_json(protocol_path, protocol)
    split_path = output / "split_indices.json"
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        raise ValueError("Output directory contains a different split")
    write_json(split_path, split)

    for replicate in seeds:
        destination = output / "endpoints" / family / f"task_{task}" / f"seed_{replicate}"
        if (destination / "complete.json").exists():
            print(f"keeping completed {family} task={task} seed={replicate}", flush=True)
            continue
        if destination.exists():
            raise FileExistsError(f"Incomplete endpoint exists: {destination}")
        destination.mkdir(parents=True)
        model_seed = replicate + (10000 if task == "b" else 0)
        seed_everything(model_seed)
        model, architecture = model_factory(
            family, config["width_scale"], config.get("group", "C4"))
        model.to(device=device, dtype=torch.float32)
        loader = make_loader(train_sets[task], config, device, model_seed + 1, train=True)
        validation_loader = make_loader(
            validation_sets[task], config, device, config["split_seed"] + ord(task))
        augmentation_rng = torch.Generator().manual_seed(model_seed + 2)
        optimizer = classification_optimizer(model, config)
        metadata = dict(config=config, family=family, task=task,
                        task_classes=list(TASKS[task]), replicate=replicate,
                        model_seed=model_seed, architecture=architecture,
                        split_file=str(split_path.resolve()),
                        environment=environment_info(device))
        write_json(destination / "config.json", metadata)
        history, best = [], float("inf")
        for epoch in range(1, config["epochs"] + 1):
            started = time.monotonic()
            rate = epoch_learning_rate(optimizer, config, epoch)
            training_metrics = train_epoch(
                model, loader, optimizer, device, augmentation, augmentation_rng,
                progress_desc=f"{family} task {task} s{replicate} e{epoch}")
            validation_metrics = evaluate_task(
                model, validation_loader, device, actions)
            history.append(dict(epoch=epoch, seconds=time.monotonic() - started,
                                train=training_metrics, validation=validation_metrics))
            if "optimizer" in config:
                history[-1]["learning_rate"] = rate
            write_json(destination / "history.json", history)
            checkpoint_metadata = dict(**metadata, epoch=epoch,
                                       validation=validation_metrics)
            save_checkpoint(destination / "last.pt", model, checkpoint_metadata)
            if validation_metrics["cross_entropy"] < best:
                best = validation_metrics["cross_entropy"]
                save_checkpoint(destination / "best.pt", model, checkpoint_metadata)
                write_json(destination / "best_validation.json",
                           dict(epoch=epoch, **validation_metrics))
            print(f"{family} task={task} seed={replicate} epoch={epoch} "
                  f"acc={validation_metrics['accuracy']:.2%} "
                  f"inv={validation_metrics['invariance_error']:.2e}", flush=True)
        write_json(destination / "complete.json",
                   dict(epochs=config["epochs"], best_validation_ce=best))


def _load_endpoint(source, config, family, task, replicate, device):
    directory = source / "endpoints" / family / f"task_{task}" / f"seed_{replicate}"
    checkpoint = directory / "best.pt"
    if not (directory / "complete.json").exists() or not checkpoint.exists():
        raise FileNotFoundError(f"Incomplete endpoint: {directory}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (payload["family"], payload["task"], payload["replicate"]) != (
            family, task, replicate):
        raise ValueError(f"Endpoint metadata mismatch: {checkpoint}")
    model, architecture = build_task_model(
        family, config["width_scale"], config.get("group", "C4"))
    if architecture != payload["architecture"]:
        raise ValueError(f"Architecture mismatch: {checkpoint}")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload, checkpoint_sha256(checkpoint)


def _heads(left, right, hidden_unmerge=None):
    source_heads = (left.fully_net[3], right.fully_net[3])
    if hidden_unmerge is None:
        transforms = (torch.eye(64, device=source_heads[0].weight.device),) * 2
    else:
        transforms = hidden_unmerge.chunk(2, dim=0)
    heads = {}
    with torch.no_grad():
        for task, source, transform in zip(TASKS, source_heads, transforms):
            head = nn.Linear(64, 5, device=source.weight.device,
                             dtype=source.weight.dtype)
            head.weight.copy_(source.weight @ transform.to(
                device=source.weight.device, dtype=source.weight.dtype))
            head.bias.copy_(source.bias)
            heads[task] = head
    return heads


def _average_models(left, right):
    merged = copy.deepcopy(left)
    state = {}
    for key, value in left.state_dict().items():
        other = right.state_dict()[key]
        state[key] = ((value + other) / 2 if value.is_floating_point()
                      else torch.maximum(value, other))
    merged.load_state_dict(state, strict=True)
    return merged


def _field_map(zip_map, order):
    identity = torch.eye(order, dtype=zip_map.merge.dtype)
    return RegularZipMap(
        zip_map.merge, zip_map.unmerge,
        torch.kron(zip_map.merge.contiguous(), identity),
        torch.kron(zip_map.unmerge.contiguous(), identity),
        zip_map.metadata,
    )


def _wrap_and_evaluate(backbone, heads, calibration_loader, validation_loaders,
                       device, actions, recalibration_examples, input_actions):
    recalibrated = recalibrate_batch_norm(
        backbone, calibration_loader, device, recalibration_examples,
        input_actions=input_actions)
    model = MultiHeadMergedModel(backbone, heads).to(device).eval()
    tasks = {task: evaluate_task(model, validation_loaders[task], device,
                                 actions, task)
             for task in TASKS}
    return model, tasks, dict(
        mean_accuracy=statistics.mean(row["accuracy"] for row in tasks.values()),
        mean_cross_entropy=statistics.mean(
            row["cross_entropy"] for row in tasks.values()),
        mean_invariance_error=statistics.mean(
            row["invariance_error"] for row in tasks.values()),
        worst_task_accuracy=min(row["accuracy"] for row in tasks.values()),
        recalibration_examples=recalibrated,
    )


def merge_tasks(config, root, source, output, device, family, seeds,
                calibration_examples=1024, recalibration_examples=4096,
                samples_per_batch=512, alpha=0.3, beta=0.125, download=False):
    validate_config(config)
    if family not in ("cnn", "eq"):
        raise ValueError("family must be cnn or eq")
    required = max(calibration_examples, recalibration_examples)
    torch.set_num_threads(config["threads"])
    train_sets, validation_sets, _ = task_datasets(root, config, download)
    combined = ConcatDataset([train_sets["a"], train_sets["b"]])
    if required > len(combined):
        raise ValueError("Not enough combined-task calibration examples")
    indices = torch.randperm(
        len(combined), generator=torch.Generator().manual_seed(
            config["split_seed"] + 271828))[:required].tolist()
    calibration_loader = make_loader(
        Subset(combined, indices), config, device, config["split_seed"] + 271828)
    validation_loaders = {
        task: make_loader(dataset, config, device, config["split_seed"] + ord(task))
        for task, dataset in validation_sets.items()}
    group_name = config.get("group", "C4").upper()
    group = planar_group(group_name)
    actions = symmetry_actions(group_name)
    input_actions = [action for _, action in actions]
    variants = (["weight_average", "channel_zipit"] if family == "cnn" else
                ["weight_average", "field_no_phase", "basic_channel",
                 "group_aware"])
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(**_protocol(config), family=family, seeds=list(seeds),
                    variants=variants, calibration_examples=calibration_examples,
                    recalibration_examples=recalibration_examples,
                    samples_per_batch=samples_per_batch, alpha=alpha, beta=beta)
    protocol_path = output / family / "protocol.json"
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output contains a different merge protocol")
    write_json(protocol_path, protocol)
    results = []

    for replicate in seeds:
        models, payloads, hashes = [], [], []
        for task in TASKS:
            model, payload, digest = _load_endpoint(
                source, config, family, task, replicate, device)
            models.append(model)
            payloads.append(payload)
            hashes.append(digest)
        destination = output / family / f"seed_{replicate}"
        destination.mkdir(parents=True, exist_ok=True)

        candidates = {}
        diagnostics = {}
        if family == "cnn":
            units = [*payloads[0]["architecture"]["cnn_channels"], 64]
            correlations, calibrated = collect_correlations(
                models, "cnn", units, calibration_loader, device,
                calibration_examples, samples_per_batch,
                input_actions=input_actions)
            maps = [match_zipit(value, alpha, beta) for value in correlations]
            merged_state = merge_state_dicts(
                models[0].state_dict(), models[1].state_dict(), models[0], "cnn", maps)
            zipped, _ = build_task_model(
                "cnn", config["width_scale"], group_name)
            zipped.load_state_dict(merged_state, strict=True)
            candidates["channel_zipit"] = (zipped.to(device),
                                             _heads(*models, maps[-1].unmerge))
            diagnostics["channel_zipit"] = dict(
                calibration_examples=calibrated,
                layers=[zip_map.metadata for zip_map in maps])
            averaged = _average_models(*models)
            candidates["weight_average"] = (averaged, _heads(*models))
            diagnostics["weight_average"] = {}
        else:
            tied = [expand_equivariant_model(model, True).to(device).eval()
                    for model in models]
            basic = [expand_equivariant_model(model, False).to(device).eval()
                     for model in models]
            regular_correlations, hidden_correlation, calibrated = (
                collect_regular_correlations(
                    tied, calibration_loader, device, calibration_examples,
                    group, input_actions, samples_per_batch))
            hidden_map = match_zipit(hidden_correlation, alpha, beta)
            group_maps = [match_regular_zipit(value, group, alpha, beta)
                          for value in regular_correlations]
            blind_maps = [_field_map(match_zipit(value[group.identity], alpha, beta),
                                     group.order)
                          for value in regular_correlations]
            module_names = [*(f"relus.{index}" for index in range(6)), "fully_net.2"]
            basic_units = [*(group.order * field for field in basic[0].fields), 64]
            basic_correlations, _ = collect_correlations(
                basic, "cnn", basic_units, calibration_loader, device,
                calibration_examples, samples_per_batch,
                module_names=module_names, input_actions=input_actions)
            basic_maps = [match_zipit(value, alpha, beta) for value in basic_correlations]
            candidates["group_aware"] = (
                merge_expanded_models(tied[0], tied[1], group_maps, hidden_map, True),
                _heads(tied[0], tied[1], hidden_map.unmerge))
            candidates["field_no_phase"] = (
                merge_expanded_models(tied[0], tied[1], blind_maps, hidden_map, True),
                _heads(tied[0], tied[1], hidden_map.unmerge))
            candidates["basic_channel"] = (
                merge_expanded_models(basic[0], basic[1], basic_maps[:6],
                                      basic_maps[6], False),
                _heads(basic[0], basic[1], basic_maps[6].unmerge))
            candidates["weight_average"] = (
                _average_models(tied[0], tied[1]), _heads(tied[0], tied[1]))
            diagnostics = {
                "group_aware": dict(calibration_examples=calibrated,
                                    layers=[item.metadata for item in group_maps],
                                    hidden=hidden_map.metadata),
                "field_no_phase": dict(calibration_examples=calibrated,
                                       layers=[item.metadata for item in blind_maps],
                                       hidden=hidden_map.metadata),
                "basic_channel": dict(
                    calibration_examples=calibrated,
                    layers=[item.metadata for item in basic_maps]),
                "weight_average": {},
            }

        for variant in variants:
            variant_dir = destination / variant
            metrics_path = variant_dir / "metrics.json"
            if metrics_path.exists():
                results.append(json.loads(metrics_path.read_text()))
                continue
            variant_dir.mkdir(parents=True, exist_ok=True)
            backbone, heads = candidates[variant]
            merged, task_metrics, aggregate = _wrap_and_evaluate(
                backbone, heads, calibration_loader, validation_loaders, device,
                actions, recalibration_examples, input_actions)
            result = dict(family=family, variant=variant, replicate=replicate,
                          tasks=task_metrics, aggregate=aggregate)
            write_json(metrics_path, result)
            write_json(variant_dir / "matching.json", dict(
                endpoint_sha256={"a": hashes[0], "b": hashes[1]},
                **diagnostics[variant]))
            checkpoint = dict(
                backbone_state={key: value.detach().cpu().clone()
                                for key, value in merged.backbone.state_dict().items()},
                heads_state={key: value.detach().cpu().clone()
                             for key, value in merged.heads.state_dict().items()},
                family=family, variant=variant, replicate=replicate,
                config=config, endpoint_sha256={"a": hashes[0], "b": hashes[1]},
                environment=environment_info(device))
            temporary = (variant_dir / "merged.pt").with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(variant_dir / "merged.pt")
            results.append(result)
            print(f"{family} {variant} seed={replicate}: "
                  f"A={task_metrics['a']['accuracy']:.2%} "
                  f"B={task_metrics['b']['accuracy']:.2%} "
                  f"mean={aggregate['mean_accuracy']:.2%} "
                  f"inv={aggregate['mean_invariance_error']:.2e}", flush=True)

    summary = []
    for variant in variants:
        rows = [row for row in results if row["variant"] == variant]
        summary.append(dict(
            family=family, variant=variant, replicates=len(rows),
            mean_accuracy=statistics.mean(
                row["aggregate"]["mean_accuracy"] for row in rows),
            accuracy_sd=(statistics.stdev(
                row["aggregate"]["mean_accuracy"] for row in rows)
                         if len(rows) > 1 else 0.0),
            task_a_accuracy=statistics.mean(
                row["tasks"]["a"]["accuracy"] for row in rows),
            task_b_accuracy=statistics.mean(
                row["tasks"]["b"]["accuracy"] for row in rows),
            mean_invariance_error=statistics.mean(
                row["aggregate"]["mean_invariance_error"] for row in rows),
        ))
    write_json(output / family / "summary.json", summary)
    write_json(output / family / "complete.json",
               dict(completed=len(results), total=len(variants) * len(seeds)))
    plot_results(output / family, results, variants)


def plot_results(output, results, variants):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"weight_average": "Weight\naverage",
              "channel_zipit": "Channel\nZipIt",
              "field_no_phase": "Field\n(no phase)",
              "basic_channel": "Unconstrained\nchannels",
              "group_aware": "Group-aware\nZipIt"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, variant in enumerate(variants):
        rows = [row for row in results if row["variant"] == variant]
        accuracies = [row["aggregate"]["mean_accuracy"] for row in rows]
        errors = [row["aggregate"]["mean_invariance_error"] for row in rows]
        axes[0].bar(index, statistics.mean(accuracies), color=f"C{index}", alpha=.8)
        axes[0].scatter([index] * len(rows), accuracies, color="black", s=18, zorder=3)
        axes[1].bar(index, statistics.mean(errors), color=f"C{index}", alpha=.8)
        axes[1].scatter([index] * len(rows), errors, color="black", s=18, zorder=3)
    for axis in axes:
        axis.set_xticks(range(len(variants)), [labels[value] for value in variants])
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Mean validation accuracy across tasks")
    axes[1].set_ylabel("Mean output invariance error")
    axes[1].set_yscale("log")
    figure.tight_layout()
    figure.savefig(output / "disjoint_task_merging.png", dpi=180)
    plt.close(figure)

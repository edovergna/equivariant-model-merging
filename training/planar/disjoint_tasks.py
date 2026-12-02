"""Training and scoring utilities for disjoint planar tasks."""
from __future__ import annotations

import json
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from common.engine import classification_optimizer, epoch_learning_rate, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, write_json
from experiments.planar.data import augmentation_for_group, training_data
from experiments.planar.models import build_model, count_parameters
from training.planar.runtime import (checkpoint_sha256, make_loader, symmetry_actions,
                                    validate_config)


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
    dataset = "CIFAR-10"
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

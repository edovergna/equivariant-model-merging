"""Training and scoring utilities for disjoint planar tasks."""
from __future__ import annotations


import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from training.planar.data import training_data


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

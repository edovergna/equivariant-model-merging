"""Task-independent classification training and finite-rotation evaluation."""
import math

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm


def classification_optimizer(model, config):
    """Preserve Adam defaults; allow the explicitly configured CIFAR SGD recipe."""
    kwargs = dict(lr=config["learning_rate"], weight_decay=config["weight_decay"])
    if config.get("optimizer", "adam") == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=config.get("momentum", 0.9), **kwargs)
    return torch.optim.Adam(model.parameters(), **kwargs)


def epoch_learning_rate(optimizer, config, epoch):
    """One-indexed epoch: the first decay applies to epoch step_size+1."""
    if "lr_step_size" in config:
        rate = config["learning_rate"] * config["lr_gamma"] ** ((epoch - 1) // config["lr_step_size"])
        for group in optimizer.param_groups:
            group["lr"] = rate
    return optimizer.param_groups[0]["lr"]


def train_epoch(model, loader, optimizer, device, augmentation, generator, progress_desc=None):
    model.train()
    loss_sum, correct, count = 0.0, 0, 0
    progress = tqdm(loader, desc=progress_desc, unit="batch", dynamic_ncols=True,
                    disable=None if progress_desc else True)
    for images, labels in progress:
        images = augmentation(images, generator).to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        correct += (logits.argmax(-1) == labels).sum().item()
        count += len(labels)
        progress.set_postfix(CE=f"{loss_sum / count:.4f}", acc=f"{correct / count:.1%}", refresh=False)
    if count == 0:
        raise ValueError("Empty training loader")
    return {"cross_entropy": loss_sum / count, "accuracy": correct / count, "examples": count}


@torch.inference_mode()
def evaluate(model, loader, device, actions, progress_desc=None):
    """Actions map tensors to transformed inputs; labels are invariant.

    Accumulators live on CPU, so no float64 or bincount support is required on MPS.
    Squared output invariance is relative to the first (identity) action.
    """
    previous = model.training
    model.eval()
    confusion = [torch.zeros(10, 10, dtype=torch.int64) for _ in actions]
    losses = [0.0] * len(actions)
    invariance_sum, max_logit_error, count = 0.0, 0.0, 0
    progress = tqdm(loader, desc=progress_desc, unit="batch", dynamic_ncols=True,
                    disable=None if progress_desc else True)
    try:
        for images, labels in progress:
            images = images.to(device)
            device_labels = labels.to(device)
            reference_logits = reference_prob = None
            for index, (_, action) in enumerate(actions):
                logits = model(action(images))
                losses[index] += F.cross_entropy(logits, device_labels, reduction="sum").item()
                probability = logits.softmax(-1)
                if index == 0:
                    reference_logits, reference_prob = logits, probability
                invariance_sum += (probability - reference_prob).square().sum().item()
                max_logit_error = max(max_logit_error, (logits - reference_logits).abs().max().item())
                predictions = logits.argmax(-1).cpu()
                confusion[index] += torch.bincount(10 * labels + predictions, minlength=100).reshape(10, 10)
            count += len(labels)
            progress.set_postfix(CE=f"{sum(losses) / (count * len(actions)):.4f}", refresh=False)
    finally:
        progress.close()
        model.train(previous)
    if count == 0 or not all(math.isfinite(value) for value in losses):
        raise ValueError("Empty evaluation set or nonfinite evaluation loss")
    total_confusion = sum(confusion)
    denominator = total_confusion.sum(1).clamp_min(1)
    return dict(
        cross_entropy=sum(losses) / (count * len(actions)),
        accuracy=total_confusion.diag().sum().item() / (count * len(actions)),
        invariance_error=invariance_sum / (count * len(actions)),
        max_logit_rotation_error=max_logit_error,
        per_class_recall=(total_confusion.diag().double() / denominator).tolist(),
        class_support=total_confusion.sum(1).tolist(),
        predicted_class_counts=total_confusion.sum(0).tolist(),
        confusion_matrix=total_confusion.tolist(),
        examples=count,
        by_rotation={name: {"cross_entropy": losses[i] / count,
                            "accuracy": confusion[i].diag().sum().item() / count}
                     for i, (name, _) in enumerate(actions)},
    )

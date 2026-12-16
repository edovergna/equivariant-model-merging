"""Portable merge maps and BatchNorm recalibration."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn



@dataclass(frozen=True)
class ZipMap:
    merge: torch.Tensor
    unmerge: torch.Tensor
    metadata: dict


@torch.inference_mode()
def recalibrate_batch_norm(model, loader, device, max_examples, rotations=True,
                           input_actions=None):
    """Re-estimate all BN running statistics without changing learned values."""
    batch_norms = [module for module in model.modules()
                   if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    if not batch_norms:
        return 0
    momenta = [module.momentum for module in batch_norms]
    for module in batch_norms:
        module.reset_running_stats()
        module.momentum = None
    model.train()
    seen = 0
    try:
        for images, _ in loader:
            remaining = max_examples - seen
            if remaining <= 0:
                break
            images = images[:remaining].to(device)
            if len(images) < 2:
                continue
            actions = input_actions
            if actions is None:
                turns = range(4) if rotations else range(1)
                actions = [lambda value, turn=turn: torch.rot90(
                    value, turn, (-2, -1)) for turn in turns]
            for action in actions:
                model(action(images))
            seen += len(images)
    finally:
        for module, momentum in zip(batch_norms, momenta):
            module.momentum = momentum
    if seen < max_examples:
        raise ValueError(f"Requested {max_examples} BN examples, found {seen}")
    return seen

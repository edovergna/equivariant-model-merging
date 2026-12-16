"""Separate-task finite-group CNN study with shared convolution prefixes and original heads.

The scalar control uses the pinned official matcher and an explicit exported
tensor-model adapter. No arbitrary channel map is pushed through group max-pooling.
"""

from __future__ import annotations

from pathlib import Path
import statistics

import torch
from torch import nn

from merging.zipit_reference import official
from training.planar.disjoint_tasks import TASKS
from common.finite_group import planar_group
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import ZipMap

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("official_scalar", "custom_scalar", "phase_blind_fields", "group_aware")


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
    if method != "official_scalar":
        raise ValueError(f"Unknown scalar matcher: {method}")
    functions, _ = official()
    result = []
    for record in statistics:
        scalar, _, diagnostic = similarities(record, group_name)
        merge, unmerge = functions["match_tensors_zipit"](
            {"cossim": scalar.clone()}, r=0.5, a=alpha, b=beta
        )
        result.append(ZipMap(merge, unmerge, dict(official=True, **diagnostic)))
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
    joint_scores = probabilities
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
        joint_score_rule="task_softmax",
    )
    return metrics, dict(logits=scores, labels=labels)


def resources(model):
    # Exclude escnn's derived eval filter caches from persistent-state accounting.
    previous = model.training
    model.train()
    state_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
    model.train(previous)
    return dict(parameters=sum(p.numel() for p in model.parameters()), state_bytes=state_bytes)

"""Scoring and stress-test actions shared by the paper's frozen evaluators."""
import torch


def transform_batches(batches, actions, seed, row_ids=None):
    """Draw one uniform action per canonical row, then apply it in loader order."""
    generator = torch.Generator().manual_seed(seed)
    count = sum(len(labels) for _, labels in batches)
    if row_ids is None:
        draws = torch.randint(len(actions), (count,), generator=generator)
    else:
        indices, universe_size = row_ids
        if len(indices) != count:
            raise ValueError('Action IDs and evaluation rows differ in length')
        draws = torch.randint(len(actions), (universe_size,), generator=generator)[indices]
    transformed = []
    offset = 0
    for images, labels in batches:
        batch_ids = draws[offset:offset + len(labels)].to(images.device)
        moved = torch.empty_like(images)
        for index, action in enumerate(actions):
            mask = batch_ids == index
            if mask.any():
                moved[mask] = action(images[mask])
        transformed.append((moved, labels))
        offset += len(labels)
    return transformed, draws


def accuracy_metrics(logits, labels, classes):
    """Use the true task for mean accuracy and the joint head scores for joint accuracy."""
    per_task = []
    for head, ids in zip(logits, classes, strict=True):
        ids = torch.as_tensor(ids)
        mask = torch.isin(labels, ids)
        if not mask.any():
            raise ValueError('Cannot score a head with an empty task')
        predictions = ids[head[mask].argmax(-1)]
        per_task.append(float((predictions == labels[mask]).double().mean()))
    joint = None
    if len(classes) > 1:
        indices = torch.as_tensor(sum(map(list, classes), []))
        probabilities = torch.cat([head.softmax(-1) for head in logits], -1)
        joint = float((indices[probabilities.argmax(-1)] == labels).double().mean())
    return dict(mean_task_accuracy=sum(per_task) / len(per_task), joint_accuracy=joint)

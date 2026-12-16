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


def prediction_correctness(logits, labels, classes):
    """Return correctness per example, keeping any leading group-action axis."""
    per_task = []
    for head, ids in zip(logits, classes, strict=True):
        ids = torch.as_tensor(ids)
        mask = torch.isin(labels, ids)
        if not mask.any():
            raise ValueError('Cannot score a head with an empty task')
        predictions = ids[head[..., mask, :].argmax(-1)]
        per_task.append(predictions == labels[mask])
    joint = None
    if len(classes) > 1:
        indices = torch.as_tensor(sum(map(list, classes), []))
        probabilities = torch.cat([head.softmax(-1) for head in logits], -1)
        joint = indices[probabilities.argmax(-1)] == labels
    return per_task, joint


def accuracy_metrics(logits, labels, classes):
    """Use the true task for mean accuracy and the joint head scores for joint accuracy."""
    per_task, joint = prediction_correctness(logits, labels, classes)
    return dict(mean_task_accuracy=sum(float(correct.double().mean()) for correct in per_task) / len(per_task),
                joint_accuracy=None if joint is None else float(joint.double().mean()))


def all_action_accuracy_metrics(logits, labels, classes, action_names):
    """Score each action and require all actions to be correct for robust accuracy."""
    per_task, joint = prediction_correctness(logits, labels, classes)
    task_by_action = torch.stack([correct.double().mean(-1) for correct in per_task]).mean(0)
    joint_by_action = None if joint is None else joint.double().mean(-1)
    return dict(
        mean_task_accuracy=float(task_by_action.mean()),
        joint_accuracy=None if joint_by_action is None else float(joint_by_action.mean()),
        all_actions_mean_task_accuracy=sum(float(correct.all(0).double().mean())
                                           for correct in per_task) / len(per_task),
        all_actions_joint_accuracy=None if joint is None else float(joint.all(0).double().mean()),
        by_action=[dict(action=action, mean_task_accuracy=float(task_by_action[i]),
                        joint_accuracy=None if joint_by_action is None else float(joint_by_action[i]))
                   for i, action in enumerate(action_names)],
    )

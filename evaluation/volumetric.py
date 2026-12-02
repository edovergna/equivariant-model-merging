"""Inference, symmetry metrics, and frozen maps for voxel specialists."""
import statistics
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset

from common.runtime import inference_flops, inference_latency
from merging.planar.zipit import ZipMap
from training.volumetric.cube import act, rotate, rotation_group
from training.volumetric.runtime import loader


class Ensemble(nn.Module):
    def __init__(self, sources):
        super().__init__()
        self.models = nn.ModuleList(sources)

    def forward(self, x, trace=None):
        logits = []
        for i, model in enumerate(self.models):
            features = {} if trace is not None else None
            logits.append(model(x, features))
            if trace is not None:
                trace.update({f'source{i}.{key}': value for key, value in features.items()})
        return tuple(logits)



def scores(logits, labels, classes, mode):
    if mode == 'same':
        # Same-task heads share the ten labels. Average their unnormalized logits.
        z = torch.stack(logits).mean(0)
        return z, labels, torch.arange(10)[z.argmax(1)]
    prediction = torch.full_like(labels, -1)
    for z, ids in zip(logits, classes):
        indices = torch.as_tensor(ids)
        mask = torch.isin(labels, indices)
        prediction[mask] = indices[z[mask].argmax(1)]
    return None, labels, prediction



def classification(pred, y, ids):
    per_class, f1 = [], []
    for k in ids:
        tp = ((pred == k) & (y == k)).sum().item()
        support, calls = (y == k).sum().item(), (pred == k).sum().item()
        per_class.append(dict(class_id=k, support=support, recall=tp / support if support else None))
        if support:
            f1.append(2 * tp / (support + calls))
    return dict(accuracy=float((pred == y).double().mean()), count=len(y),
                macro_f1=statistics.mean(f1), per_class=per_class)



def raw_outputs(value):
    return value if isinstance(value, tuple) else (value,)



def sample_indices(data, limit, seed):
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(data))
    selected = [int(order[np.flatnonzero(data.labels[order] == c)[0]]) for c in np.unique(data.labels)]
    rest = [int(i) for i in order if i not in selected]
    return (selected + rest)[:min(limit, len(data))]



@torch.inference_mode()
def evaluate(model, data, batch_size, symmetry_examples, seed, device, classes, mode, structured, group_name='O'):
    predictions, labels, raw = [], [], []
    model.eval()
    for images, y in loader(data, batch_size):
        values = tuple(z.cpu() for z in raw_outputs(model(images.to(device))))
        _, _, pred = scores(values, y, classes, mode)
        predictions.append(pred)
        labels.append(y)
        raw.append(values)
    labels, predictions = torch.cat(labels), torch.cat(predictions)
    scope = 'joint_ten_class' if mode == 'same' else 'task_aware_only'
    metrics = classification(predictions, labels, sorted(set(sum(classes, []))))
    if mode == 'specialist':
        metrics['by_task'] = {
            str(i): classification(predictions[mask], labels[mask], ids)
            for i, ids in enumerate(classes) if (mask := torch.isin(labels, torch.tensor(ids))).any()
        }
    indices = sample_indices(data, symmetry_examples, seed)
    _, rotations = rotation_group(group_name)
    correct_by_rotation, robust, output_diffs = torch.zeros(len(rotations), dtype=torch.long), 0, 0.
    hidden_errors = {}
    for images, y in loader(Subset(data, indices), batch_size):
        images = images.to(device)
        reference_trace = {} if structured else None
        reference = tuple(z.cpu() for z in raw_outputs(model(images, reference_trace)))
        mask = torch.ones_like(y, dtype=torch.bool)
        for g, rotation in enumerate(rotations):
            trace = {} if structured else None
            candidate = tuple(z.cpu() for z in raw_outputs(model(rotate(images, rotation), trace)))
            output_diffs = max(output_diffs, *(float((a - b).abs().max()) for a, b in zip(reference, candidate)))
            _, _, p = scores(candidate, y, classes, mode)
            correct = p == y
            correct_by_rotation[g] += correct.sum()
            mask &= correct
            if structured:
                for key, x in reference_trace.items():
                    want, got = act(x, g, group_name).double(), trace[key].double()
                    error = float((want - got).norm() / want.norm().clamp_min(1e-12))
                    hidden_errors[key] = max(error, hidden_errors.get(key, 0.))
        robust += mask.sum().item()
    if structured and max(hidden_errors.values()) > 5e-5:
        raise AssertionError(f'Float32 hidden cube-equivariance failure: {hidden_errors}')
    if structured and output_diffs > 2e-4:
        raise AssertionError(f'Float32 logit invariance failure: {output_diffs}')
    accuracies = (correct_by_rotation.double() / len(indices)).tolist()
    return dict(scoring=scope, **metrics, symmetry=dict(
        rows=data.ids[indices].tolist(), by_rotation=accuracies,
        mean_accuracy=statistics.mean(accuracies), worst_accuracy=min(accuracies),
        robust_accuracy=robust / len(indices), max_absolute_logit_difference=output_diffs,
        max_hidden_relative_error=hidden_errors or None,
    )), dict(archive_rows=torch.as_tensor(data.ids.copy()), labels=labels, predictions=predictions,
             logits=tuple(torch.cat(z) for z in zip(*raw)))



@torch.inference_mode()
def resources(model, image, device):
    model.eval()
    flops = inference_flops(model, image)
    for _ in range(3):
        model(image)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        model(image)
        torch.cuda.synchronize(device)
        memory = torch.cuda.max_memory_allocated(device)
        latency = inference_latency(model, image, warmup=5, iterations=15, rounds=3)
    else:
        times = []
        for _ in range(10):
            start = time.perf_counter()
            model(image)
            times.append((time.perf_counter() - start) * 1000)
        latency, memory, base = dict(wall_ms=statistics.median(times)), None, None
    return dict(flops=flops, flop_convention='2 FLOPs per multiply-add; dense convolution and matmul',
                parameters=sum(p.numel() for p in model.parameters()), batch_one_latency=latency,
                peak_cuda_allocated_bytes=memory, additional_cuda_forward_peak_bytes=memory-base if memory else None)



def portable_maps(variants):
    return {name: {key: dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata)
                   for key, m in maps.items()} for name, maps in variants.items()}



def loaded_maps(path):
    return {name: {key: ZipMap(**m) for key, m in maps.items()}
            for name, maps in torch.load(path, weights_only=True, map_location='cpu').items()}

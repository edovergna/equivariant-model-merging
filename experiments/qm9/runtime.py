"""Pinned model loading, shared QM9 data preparation, and inference checks."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".deps/PlatonicTransformers"))

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader

spec = importlib.util.spec_from_file_location(
    "qm9_merge_upstream", ROOT / ".deps/PlatonicTransformers/mains/main_qm9_regr.py"
)
qm9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm9)

TASKS = ("alpha", "mu", "gap")
COLUMNS = (1, 0, 4)
PAIRS = (("alpha", "mu"), ("alpha", "gap"), ("mu", "gap"))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sources(checkpoints=None):
    models, records, paths, splits = {}, {}, {}, None
    for task in TASKS:
        run = ROOT / f"results/qm9/{task}_pilot/seed_0"
        record = json.loads((run / "complete.json").read_text())
        if record["epochs_completed"] != 200:
            raise ValueError(f"Incomplete endpoint: {task}")
        path = record["best_checkpoint"] if checkpoints is None else checkpoints[task]
        model = qm9.QM9Model.load_from_checkpoint(
            path, map_location="cpu", weights_only=False
        ).eval()
        if model.config.dataset.target != task or model.config.seed != 0:
            raise ValueError(f"Unexpected task/seed: {task}")
        if model.config.model.compile or model.config.training.ema_enabled:
            raise ValueError("Requires uncompiled, non-EMA pilot models")
        with np.load(run / "split_indices.npz") as data:
            current = {key: data[key].copy() for key in ("train", "val", "test")}
        if splits is None:
            splits = current
        else:
            for key in splits:
                np.testing.assert_array_equal(current[key], splits[key])
            reference = models[TASKS[0]]
            if model.config.model != reference.config.model:
                raise ValueError("Architecture mismatch")
            for name in ("avg_num_nodes", "khot_embedding_tensor"):
                torch.testing.assert_close(
                    getattr(model, name), getattr(reference, name), atol=0, rtol=0
                )
        models[task], records[task], paths[task] = model, record, str(path)
    return models, records, paths, splits


def prepare_data(model, validation_indices, calibration_indices=None):
    dataset = QM9(root=str(ROOT / model.config.dataset.data_dir))
    dataset._data.y = dataset._data.y[:, list(COLUMNS)]

    def batches(indices):
        return list(DataLoader(dataset[indices.tolist()], batch_size=32, shuffle=False))

    probe = Batch.from_data_list([dataset[int(i)] for i in validation_indices[:8]])
    return SimpleNamespace(
        dataset=dataset,
        validation=batches(validation_indices),
        probe=probe,
        calibration=[] if calibration_indices is None else batches(calibration_indices),
    )


@torch.inference_mode()
def predict(model, loader, device, specialist=False):
    model.to(device).eval()
    outputs, targets = [], []
    for batch in loader:
        value = model(batch.to(device))
        if specialist:
            value = value * model.scale + model.shift
        outputs.append(value.cpu())
        targets.append(batch.y.cpu())
    model.cpu()
    return torch.cat(outputs), torch.cat(targets)


@torch.inference_mode()
def symmetry(model, probe, device, atol=None, rtol=None):
    model.to(device).eval()
    graph = probe.clone().to(device)
    positions = graph.pos.clone()
    reference = model(graph)
    errors = []
    for matrix in model.group.elements:
        graph.pos = positions @ matrix.type_as(positions).T
        errors.append((model(graph) - reference).abs().cpu())
    model.cpu()
    errors = torch.stack(errors)
    result = {
        "rotations": len(errors),
        "per_task_max_absolute_error": errors.amax((0, 1)).tolist(),
        "max_absolute_error": float(errors.max()),
    }
    if atol is not None and rtol is not None:
        allowed = atol + rtol * reference.detach().abs().cpu()
        result.update(
            {
                "atol": atol,
                "rtol": rtol,
                "max_error_over_tolerance": float((errors / allowed.clamp_min(1e-30)).max()),
                "within_tolerance": bool(
                    torch.isfinite(errors).all() and (errors <= allowed).all()
                ),
            }
        )
    return result


def save_checked(model, path, metadata, probe, device):
    from multitask_model import save_bundle, load_bundle

    save_bundle(model, path, metadata)
    restored = load_bundle(path)
    actual, _ = predict(restored, [probe], device)
    expected, _ = predict(model, [probe], device)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-6)
    return float((actual - expected).abs().max())


@torch.inference_mode()
def latency(model, batch, device, repeats=10):
    """Measure both heads together on the same batch, excluding device transfers."""
    model.to(device).eval()
    batch = batch.clone().to(device)
    for _ in range(3):
        model(batch)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        model(batch)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000 / repeats
    model.cpu()
    return {
        "milliseconds_per_two_task_batch": elapsed,
        "molecules": batch.num_graphs,
        "warmup_iterations": 3,
        "measured_iterations": repeats,
    }

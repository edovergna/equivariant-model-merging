"""Device selection, reproducibility, and portable artifact helpers."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import statistics
import time

import numpy as np
import torch


def artifact_path(value):
    """Resolve relocated result paths without rewriting provenance."""
    path = Path(value)
    root = Path(__file__).resolve().parents[1]
    if path.is_absolute():
        try:
            relative = path.relative_to(root)
        except ValueError:
            return path
    else:
        if path.exists():
            return path
        relative = path

    candidate = root / relative
    if candidate.exists():
        return candidate
    if len(relative.parts) > 1 and relative.parts[0] == 'results':
        layout = root / 'results' / '.relocations.json'
        if layout.exists():
            moved = json.loads(layout.read_text()).get(relative.parts[1])
            if moved:
                candidate = root / 'results' / moved / Path(*relative.parts[2:])
                if candidate.exists():
                    return candidate
    return path


def select_device(requested):
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        requested = next(d for d in ("cuda", "mps", "cpu") if available[d])
    if not available.get(requested, False):
        raise ValueError(f"Requested device {requested!r} is unavailable; availability: {available}")
    return torch.device(requested)


@torch.inference_mode()
def inference_flops(forward, images):
    """Convolution/matmul FLOPs (2 per multiply-add); excludes other operations."""
    from torch.utils.flop_counter import FlopCounterMode

    # Exclude cold initialization/filter expansion from steady-state inference.
    forward(images)
    with FlopCounterMode(display=False) as counter:
        forward(images)
    return dict(total=counter.get_total_flops(),
                by_operator={str(k): v for k, v in counter.flop_counts["Global"].items()})


@torch.inference_mode()
def inference_latency(forward, images, warmup=10, iterations=50, rounds=3):
    """Resident-input eager latency; CUDA events and synchronized wall time."""
    if min(warmup, iterations, rounds) < 1:
        raise ValueError("Warmup, iterations and rounds must be positive")
    if images.device.type != "cuda":
        raise ValueError("GPU latency measurement requires CUDA inputs")
    for _ in range(warmup):
        forward(images)
    wall, stream = [], []
    for _ in range(rounds):
        torch.cuda.synchronize(images.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        start.record()
        for _ in range(iterations):
            forward(images)
        end.record()
        end.synchronize()
        wall.append(1000 * (time.perf_counter() - started) / iterations)
        stream.append(start.elapsed_time(end) / iterations)
    return dict(wall_ms=statistics.median(wall), cuda_ms=statistics.median(stream),
                wall_ms_rounds=wall, cuda_ms_rounds=stream,
                images_per_second=1000 * len(images) / statistics.median(wall))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def write_json(path, content):
    path = Path(path)
    # Include the process id so independent Slurm array tasks can safely write
    # the same shared protocol/split file before atomically replacing it.
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, model, metadata):
    # escnn adds derived convolution caches in eval mode. Save canonical training
    # state only, so strict loading into a fresh training-mode model works.
    previous = model.training
    model.train()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.train(previous)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": state, **metadata}, temporary)
    temporary.replace(path)


def move_tensors(value, device):
    """Recursively move tensor-containing optimizer state or metadata."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_tensors(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_tensors(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensors(item, device) for item in value)
    return value


def environment_info(device):
    versions = {}
    for package in ("torch", "torchvision", "escnn", "numpy", "scipy", "lie-learn", "py3nj"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return dict(platform=platform.platform(), device=str(device), versions=versions,
                git_revision=revision, git_dirty=dirty,
                mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"))

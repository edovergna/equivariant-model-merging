#!/usr/bin/env python3
"""Spherical classification: prepare, check, benchmark, and train."""
import argparse
import copy
import json
import importlib.metadata
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("S2CNN_CACHE", str(ROOT / ".cache/spherical_mnist/fourier"))
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / ".cache/spherical_mnist/cupy"))
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml
from common.runtime import seed_everything, write_json, environment_info
from models import build, REVISION
from data import prepare, project, rotations, digest

TASKS = {"all": list(range(10)), "digits0_4": list(range(5)), "digits5_9": list(range(5, 10))}


def task_selection(labels, classes):
    """Select original digit IDs and map them to consecutive classifier labels."""
    classes = list(classes)
    if (
        len(classes) < 2
        or len(set(classes)) != len(classes)
        or any(c not in range(10) for c in classes)
    ):
        raise ValueError("Task classes must be distinct MNIST digit IDs")
    lookup = torch.full((10,), -1, dtype=torch.long)
    lookup[classes] = torch.arange(len(classes))
    mapped = lookup[labels]
    mask = mapped >= 0
    return mask, mapped[mask]


def loaders(config):
    source, train_ids, cached, cache_path = prepare(config)
    classes = config.get("class_ids", TASKS["all"])
    train_mask, train_labels = task_selection(source.targets[train_ids], classes)
    val_mask, val_labels = task_selection(cached["labels"], classes)
    train_ids, val_ids = train_ids[train_mask.numpy()], cached["base_ids"][val_mask.numpy()]
    if not len(train_ids) or not len(val_ids) or np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Task requires nonempty, disjoint training and validation splits")
    training = TensorDataset(source.data[train_ids], train_labels)
    validation = TensorDataset(cached["images"][val_mask, :, None], val_labels)
    return training, validation, train_ids, val_ids, cache_path


def epoch(model, loader, optimizer, config, rng, device, limit=None):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    started = time.perf_counter()
    for index, (images, labels) in enumerate(loader):
        images = (
            project(images.to(device), config["bandwidth"], rotations(len(images), rng))
            .float()
            .div(255)
            .unsqueeze(1)
        )
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        total += len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        loss_sum += loss.item() * len(labels)
        if limit and index + 1 >= limit:
            break
    if device == "cuda":
        torch.cuda.synchronize()
    return {
        "cross_entropy": loss_sum / total,
        "accuracy": correct / total,
        "examples": total,
        "seconds": time.perf_counter() - started,
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    count, loss_sum = 0, 0.0
    correct = torch.zeros(2, dtype=torch.int64)
    invariance = 0.0
    for images, labels in loader:
        images = images.to(device).float().div(255)
        logits = model(images.flatten(0, 1)).reshape(len(images), 2, -1)
        truth = labels.to(device)
        loss_sum += F.cross_entropy(logits[:, 1], truth, reduction="sum").item()
        correct += (logits.argmax(-1).cpu() == labels[:, None]).sum(0)
        probability = logits.softmax(-1)
        invariance += (probability[:, 0] - probability[:, 1]).square().sum().item()
        count += len(labels)
    return {
        "rotated_cross_entropy": loss_sum / count,
        "rotated_accuracy": correct[1].item() / count,
        "unrotated_accuracy": correct[0].item() / count,
        "probability_invariance_error": invariance / count,
        "examples": count,
    }


def checkpoint(path, model, optimizer, config, metadata, epoch_number, rng, order):
    payload = {
        "format": "spherical-mnist-classifier-v1",
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "config": config,
        "metadata": metadata,
        "epoch": epoch_number,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "augmentation_rng": rng.get_state(),
        "order_rng": order.get_state(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args, config):
    device = args.device
    seed_everything(args.seed)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    model, architecture = build(args.family, config["bandwidth"], config["num_classes"])
    model.to(device)
    training, validation, train_ids, val_ids, cache_path = loaders(config)
    order = torch.Generator().manual_seed(args.seed + 2000)
    rng = torch.Generator().manual_seed(args.seed + 3000)
    training_loader = DataLoader(
        training, batch_size=config["batch_size"], shuffle=True, generator=order
    )
    validation_loader = DataLoader(validation, batch_size=config["batch_size"], shuffle=False)
    np.savez(out / "split_indices.npz", train=train_ids, validation=val_ids)
    effective = {**config, "family": args.family, "seed": args.seed}
    metadata = {
        "upstream_revision": REVISION,
        "sources": json.loads((ROOT / ".deps/spherical_sources.json").read_text()),
        "architecture": architecture,
        "validation_cache": str(cache_path),
        "environment": environment_info(device),
        "code_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        "cupy_version": importlib.metadata.version("cupy-cuda12x"),
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "test_evaluated": False,
        "augmentation": "Online Haar SO(3) per image, both architectures; seed-matched data order/rotations",
        "adaptations": "Provided S2ConvNet_deep; provided CNN topology with widths parameter-matched, inputs scaled to [0,1], fresh per-image rotations; not an exact reproduction of the paper architecture search",
        "task": {
            "name": config["task"],
            "class_ids": config["class_ids"],
            "local_to_digit": {str(i): digit for i, digit in enumerate(config["class_ids"])},
            "training_examples": len(training),
            "validation_examples": len(validation),
            "training_label_counts": torch.bincount(
                training.tensors[1], minlength=config["num_classes"]
            ).tolist(),
            "validation_label_counts": torch.bincount(
                validation.tensors[1], minlength=config["num_classes"]
            ).tolist(),
            "split_policy": "Filter the original shared 55000/5000 split by digit before training; reuse its fixed projected validation views",
        },
    }
    write_json(out / "config.json", effective)
    write_json(out / "provenance.json", metadata)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"][args.family])
    best, best_epoch, bad = -1.0, 0, 0
    history = []
    start = time.perf_counter()
    for number in range(1, args.epochs + 1):
        train_metrics = epoch(model, training_loader, optimizer, config, rng, device)
        val = evaluate(model, validation_loader, device)
        row = {"epoch": number, "train": train_metrics, "validation": val}
        history.append(row)
        print(json.dumps(row), flush=True)
        checkpoint(out / "last.pt", model, optimizer, effective, metadata, number, rng, order)
        if val["rotated_accuracy"] > best:
            best, best_epoch, bad = val["rotated_accuracy"], number, 0
            checkpoint(out / "best.pt", model, optimizer, effective, metadata, number, rng, order)
        else:
            bad += 1
        write_json(out / "metrics.json", history)
        if bad >= config["patience"] and not args.benchmark:
            break
    restored, _ = build(args.family, config["bandwidth"], config["num_classes"])
    saved = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    restored.load_state_dict(saved["state_dict"], strict=True)
    restored.to(device)
    final = evaluate(restored, validation_loader, device)
    if abs(final["rotated_accuracy"] - best) > 1e-12:
        raise RuntimeError("Best checkpoint does not reproduce")
    elapsed = time.perf_counter() - start
    result = {
        "family": args.family,
        "seed": args.seed,
        "epochs_completed": number,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best,
        "best_checkpoint": str(out / "best.pt"),
        "validation": final,
        "elapsed_seconds": elapsed,
        "parameters": architecture["parameters"],
        "test_evaluated": False,
        "task": config["task"],
        "class_ids": config["class_ids"],
        "num_classes": config["num_classes"],
    }
    if args.benchmark:
        result["projected_seconds_per_seed"] = elapsed * config["epochs"]
        result["projected_sbu_per_seed"] = elapsed * config["epochs"] / 3600 * 128
    write_json(out / "complete.json", result)
    return result


def dispatch(args, config):
    path = args.output_dir / "training_jobs.json"
    records = json.loads(path.read_text()) if path.exists() else []
    for family in ("s2cnn", "cnn"):
        if any(record["family"] == family for record in records):
            continue
        timing = json.loads((args.output_dir / family / "complete.json").read_text())
        if timing["epochs_completed"] != 1 or timing["family"] != family:
            raise RuntimeError("Both full one-epoch benchmarks must succeed before dispatch")
        seconds = math.ceil((timing["projected_seconds_per_seed"] * 1.3 + 600) / 60) * 60
        hours, remain = divmod(seconds, 3600)
        minutes, seconds = divmod(remain, 60)
        for seed in (0, 1):
            if (ROOT / f"results/spherical_mnist/classification/{family}/seed_{seed}").exists():
                raise RuntimeError(f"Existing training output for {family}, seed {seed}")
        command = [
            "sbatch",
            "--parsable",
            "--array=0-1%2",
            f"--time={hours:02d}:{minutes:02d}:{seconds:02d}",
            f"--job-name=equi-mm-spherical-{family}",
            f"--export=ALL,SPHERICAL_FAMILY={family},SPHERICAL_CONFIG={args.config.resolve()}",
        ]
        if os.environ.get("SLURM_JOB_ID"):
            command.append("--dependency=afterok:" + os.environ["SLURM_JOB_ID"])
        command.append(str(ROOT / "jobs/29_train_spherical_mnist.sh"))
        submitted = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
        record = {
            "family": family,
            "seeds": [0, 1],
            "job_id": submitted.stdout.strip(),
            "requested_time": command[3],
            "measured_epoch_seconds": timing["elapsed_seconds"],
            "estimated_sbu_per_seed": timing["projected_sbu_per_seed"],
            "scheduler_messages": submitted.stderr,
            "command": command,
        }
        records.append(record)
        write_json(path, records)
        print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "check", "check-tasks", "train", "benchmark", "dispatch")
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/spherical_mnist/pilot.yaml")
    parser.add_argument("--family", choices=("s2cnn", "cnn"), default="s2cnn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", choices=TASKS, default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    config.update(task=args.task, class_ids=TASKS[args.task], num_classes=len(TASKS[args.task]))
    args.benchmark = args.command == "benchmark"
    args.epochs = 1 if args.benchmark else (args.epochs or config["epochs"])
    if args.command == "dispatch":
        if args.task != "all":
            parser.error("Task-specific runs use the direct training launcher")
        if args.output_dir is None:
            parser.error("--output-dir is required")
        dispatch(args, config)
    elif args.command == "prepare":
        training, validation, train_ids, val_ids, path = loaders(config)
        print(
            json.dumps(
                {
                    "task": args.task,
                    "class_ids": config["class_ids"],
                    "train": len(train_ids),
                    "validation": len(val_ids),
                    "cache": str(path),
                }
            )
        )
    elif args.command in ("check", "check-tasks"):
        from checks import run, task_checks

        if args.command == "check-tasks":
            result = task_checks(args.device, config)
            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=False)
                write_json(args.output_dir / "complete.json", result)
        else:
            run(args.device)
    else:
        if args.output_dir is None:
            parser.error("--output-dir is required")
        print(json.dumps(train(args, config), indent=2), flush=True)


if __name__ == "__main__":
    main()

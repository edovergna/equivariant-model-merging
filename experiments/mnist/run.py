"""Training validation for the planar MNIST experiment."""
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from common.engine import evaluate, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, seed_worker, write_json
from experiments.mnist.data import augment_c4, training_data, test_data
from experiments.mnist.models import build_model


def rotation_actions():
    return [(str(90 * turn), lambda x, k=turn: torch.rot90(x, k, (-2, -1))) for turn in range(4)]


def validate_config(config):
    expected = {"experiment", "models", "seeds", "epochs", "batch_size", "learning_rate",
                "weight_decay", "width_scale", "validation_size", "split_seed", "train_limit",
                "validation_limit", "num_workers", "threads"}
    if set(config) != expected:
        raise ValueError(f"Config fields differ: missing={expected-set(config)}, extra={set(config)-expected}")
    if config["experiment"] != "mnist":
        raise ValueError("Only the planar mnist experiment is implemented")
    if not config["models"] or set(config["models"]) - {"eq", "cnn"}:
        raise ValueError("models must contain eq and/or cnn")
    if len(set(config["models"])) != len(config["models"]):
        raise ValueError("Duplicate model families")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Need distinct base seeds")
    for seed in [*config["seeds"], config["split_seed"]]:
        if not isinstance(seed, int) or not 0 <= seed < 2**32 - 2:
            raise ValueError("Seeds must be nonnegative 32-bit integers")
    for key in ("epochs", "batch_size", "threads"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["batch_size"] < 2:
        raise ValueError("Batch normalization requires a training batch size of at least 2")
    if not 10 <= config["validation_size"] < 60000:
        raise ValueError("validation_size must be between 10 and 59999")
    for key, maximum in (("train_limit", 60000 - config["validation_size"]),
                         ("validation_limit", config["validation_size"])):
        if config[key] is not None and not 10 <= config[key] <= maximum:
            raise ValueError(f"{key} must be null or between 10 and {maximum}")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    if config["num_workers"] < 0 or not 0 < config["width_scale"] <= 4:
        raise ValueError("Invalid workers or width_scale")


def make_loader(dataset, config, device, seed, train=False):
    return DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=train,
        # Avoid singleton final batches in BatchNorm1d without dropping others.
        drop_last=train and len(dataset) % config["batch_size"] == 1,
        num_workers=config["num_workers"], pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
    )


def train(config, root, output, device, download=False):
    validate_config(config)
    torch.set_num_threads(config["threads"])
    destinations = [output / f"seed_{s}" / family for s in config["seeds"] for family in config["models"]]
    occupied = [str(p) for p in destinations if p.exists()]
    if occupied:
        raise FileExistsError(f"Refusing to overwrite existing runs: {occupied}. Choose a new --output-dir.")
    protocol = {k: v for k, v in config.items() if k not in ("models", "seeds")}
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different training protocol; choose a new --output-dir")
    training, validation, split = training_data(root, config, download)
    # All families/seeds share one persisted split. Prevent mixing protocols.
    output.mkdir(parents=True, exist_ok=True)
    write_json(protocol_file, protocol)
    split_file = output / "split_indices.json"
    if split_file.exists() and json.loads(split_file.read_text()) != split:
        raise ValueError("Output directory already contains a different data split")
    write_json(split_file, split)
    for seed in config["seeds"]:
        for family in config["models"]:
            destination = output / f"seed_{seed}" / family
            destination.mkdir(parents=True, exist_ok=False)
            seed_everything(seed)
            model, architecture = build_model(family, config["width_scale"])
            model.to(device=device, dtype=torch.float32)
            metadata = dict(config=config, family=family, seed=seed, architecture=architecture,
                            environment=environment_info(device),
                            data_root=str(root.resolve()), split_file=str(split_file.resolve()))
            write_json(destination / "config.json", metadata)
            loader = make_loader(training, config, device, seed + 1, train=True)
            val_loader = make_loader(validation, config, device, config["split_seed"])
            augmentation_rng = torch.Generator().manual_seed(seed + 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                         weight_decay=config["weight_decay"])
            print(f"{family} seed={seed}: {architecture['trainable_parameters']:,} parameters, "
                  f"device={device}, train={len(training)}, validation={len(validation)}", flush=True)
            initial = evaluate(model, val_loader, device, rotation_actions())
            write_json(destination / "initial_validation.json", initial)
            history, best = [], float("inf")
            for epoch in range(1, config["epochs"] + 1):
                start = time.monotonic()
                training_metrics = train_epoch(model, loader, optimizer, device, augment_c4, augmentation_rng)
                validation_metrics = evaluate(model, val_loader, device, rotation_actions())
                history.append(dict(epoch=epoch, seconds=time.monotonic() - start,
                                    train=training_metrics, validation=validation_metrics))
                write_json(destination / "history.json", history)
                checkpoint_metadata = dict(**metadata, epoch=epoch, validation=validation_metrics)
                save_checkpoint(destination / "last.pt", model, checkpoint_metadata)
                if validation_metrics["cross_entropy"] < best:
                    best = validation_metrics["cross_entropy"]
                    save_checkpoint(destination / "best.pt", model, checkpoint_metadata)
                    write_json(destination / "best_validation.json", dict(epoch=epoch, **validation_metrics))
                print(f"  epoch {epoch:02d}/{config['epochs']} train CE={training_metrics['cross_entropy']:.4f} "
                      f"val CE={validation_metrics['cross_entropy']:.4f} "
                      f"acc={validation_metrics['accuracy']:.2%} "
                      f"inv={validation_metrics['invariance_error']:.2e}", flush=True)
            write_json(destination / "complete.json", {"epochs": config["epochs"], "best_validation_ce": best})
    plot(output)


def evaluate_checkpoint(checkpoint, root, device, split="validation", download=False):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    validate_config(config)
    torch.set_num_threads(config["threads"])
    seed_everything(payload["seed"])
    model, architecture = build_model(payload["family"], config["width_scale"])
    if architecture != payload["architecture"]:
        raise ValueError("Reconstructed architecture differs from checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32)
    if split == "validation":
        _, dataset, _ = training_data(root, config, download)
    else:
        dataset = test_data(root, download)
    result = evaluate(model, make_loader(dataset, config, device, config["split_seed"]), device, rotation_actions())
    path = checkpoint.with_name(f"{checkpoint.stem}_{split}_evaluation.json")
    write_json(path, dict(checkpoint=str(checkpoint.resolve()), split=split,
                          environment=environment_info(device), **result))
    print(json.dumps(result, indent=2))
    print(f"Saved {path}")


def plot(output):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = sorted(output.glob("seed_*/*/history.json"))
    if not runs:
        raise FileNotFoundError(f"No training histories in {output}")
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    summaries = []
    for path in runs:
        history = json.loads(path.read_text())
        label = f"{path.parent.name} / {path.parent.parent.name}"
        epochs = [r["epoch"] for r in history]
        for axis, metric, title in zip(axes, ("cross_entropy", "accuracy", "invariance_error"),
                                      ("Validation cross-entropy", "Validation accuracy", "Output invariance error")):
            axis.plot(epochs, [r["validation"][metric] for r in history], label=label)
            axis.set(title=title, xlabel="Epoch")
            axis.grid(alpha=0.2)
        best = json.loads((path.parent / "best_validation.json").read_text())
        summaries.append(dict(run=label, complete=(path.parent / "complete.json").exists(),
                              best_epoch=best["epoch"], **{k: best[k] for k in
                              ("cross_entropy", "accuracy", "invariance_error", "per_class_recall")}))
    axes[1].set_ylim(0, 1)
    axes[2].set_yscale("symlog", linthresh=1e-12)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "training.png", dpi=160)
    plt.close(figure)
    write_json(output / "summary.json", summaries)

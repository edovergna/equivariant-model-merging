"""Runtime helpers for planar specialist training."""
import hashlib

import torch
from torch.utils.data import DataLoader

from common.runtime import seed_worker
from training.planar.data import transform_d4


D4_ACTION_LABELS = ("r0", "r90", "r180", "r270",
                    "flip-r0", "flip-r90", "flip-r180", "flip-r270")



def rotation_actions():
    return [(str(90 * turn), lambda x, k=turn: torch.rot90(x, k, (-2, -1))) for turn in range(4)]



def symmetry_group(config):
    return config.get("group", "C4").upper()



def symmetry_actions(group="C4"):
    group = group.upper()
    if group == "C4":
        return rotation_actions()
    if group == "D4":
        return [(label, lambda x, element=element: transform_d4(x, element))
                for element, label in enumerate(D4_ACTION_LABELS)]
    raise ValueError(f"Unsupported planar symmetry group: {group}")



def add_symmetry_protocol(protocol, group, field="rotations"):
    """Record actions while retaining the exact historical C4 schema."""
    if group == "C4":
        protocol[field] = [0, 90, 180, 270]
    elif group == "D4":
        protocol["group"] = group
        protocol["actions"] = list(D4_ACTION_LABELS)
    else:
        raise ValueError(f"Unsupported planar symmetry group: {group}")
    return protocol



def validate_config(config):
    required = {"experiment", "models", "seeds", "epochs", "batch_size", "learning_rate",
                "weight_decay", "width_scale", "validation_size", "split_seed", "train_limit",
                "validation_limit", "num_workers", "threads"}
    optional = {"group", "dataset", "optimizer", "momentum", "lr_step_size", "lr_gamma"}
    if not required.issubset(config) or set(config) - required - optional:
        raise ValueError(
            f"Config fields differ: missing={required-set(config)}, "
            f"extra={set(config)-required-optional}")
    if config["experiment"] != "cifar10" or config.get("dataset", "cifar10") != "cifar10":
        raise ValueError("This planar training config must specify CIFAR-10")
    if symmetry_group(config) not in ("C4", "D4"):
        raise ValueError("group must be C4 or D4")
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
    dataset_size = 50000
    if not 10 <= config["validation_size"] < dataset_size:
        raise ValueError(f"validation_size must be between 10 and {dataset_size - 1}")
    for key, maximum in (("train_limit", dataset_size - config["validation_size"]),
                         ("validation_limit", config["validation_size"])):
        if config[key] is not None and not 10 <= config[key] <= maximum:
            raise ValueError(f"{key} must be null or between 10 and {maximum}")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    if config.get("optimizer", "adam") not in ("adam", "sgd"):
        raise ValueError("optimizer must be adam or sgd")
    if not 0 <= config.get("momentum", 0.9) < 1:
        raise ValueError("momentum must be in [0,1)")
    if ("lr_step_size" in config) != ("lr_gamma" in config):
        raise ValueError("lr_step_size and lr_gamma must be specified together")
    if "lr_step_size" in config and (not isinstance(config["lr_step_size"], int)
            or config["lr_step_size"] < 1 or not 0 < config["lr_gamma"] <= 1):
        raise ValueError("Invalid step learning-rate schedule")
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



def checkpoint_sha256(path):
    from common.runtime import artifact_path
    path = artifact_path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

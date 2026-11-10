"""Training validation for the planar MNIST experiment."""
import json
import hashlib
import itertools
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from common.engine import evaluate, train_epoch
from common.runtime import (environment_info, move_tensors, save_checkpoint,
                            seed_everything, seed_worker, write_json)
from experiments.mnist.data import (augmentation_for_group, training_data,
                                    test_data, transform_d4)
from experiments.mnist.models import build_model


# Permuting channels changes CUDA convolution accumulation order. Full-width
# aligned endpoints can therefore differ slightly despite being mathematically
# equivalent; incorrect permutations produce errors orders of magnitude larger.
ALIGNMENT_MAX_LOGIT_DIFFERENCE = 1e-2
ALIGNMENT_MAX_PROBABILITY_DIFFERENCE = 1e-3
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


def build_configured_model(family, config):
    if config.get("dataset") == "cifar10":
        raise ValueError("CIFAR-10 uses experiments.mnist.residual, not the grayscale tutorial CNN")
    return build_model(family, config["width_scale"], symmetry_group(config))


def independent_seed_pairs(seeds, pairing="all"):
    """Return either every seed pair or non-overlapping adjacent pairs."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Need at least two distinct seeds")
    if pairing == "all":
        return list(itertools.combinations(seeds, 2))
    if pairing == "disjoint":
        if len(seeds) % 2:
            raise ValueError("Disjoint pairing requires an even number of seeds")
        return list(zip(seeds[::2], seeds[1::2]))
    raise ValueError(f"Unknown seed pairing: {pairing}")


def validate_config(config):
    required = {"experiment", "models", "seeds", "epochs", "batch_size", "learning_rate",
                "weight_decay", "width_scale", "validation_size", "split_seed", "train_limit",
                "validation_limit", "num_workers", "threads"}
    optional = {"group", "dataset", "optimizer", "momentum", "lr_step_size", "lr_gamma"}
    if not required.issubset(config) or set(config) - required - optional:
        raise ValueError(
            f"Config fields differ: missing={required-set(config)}, "
            f"extra={set(config)-required-optional}")
    if config["experiment"] not in ("mnist", "cifar10"):
        raise ValueError("Expected a planar mnist or cifar10 experiment")
    dataset = config.get("dataset", "mnist")
    if dataset not in ("mnist", "fashion_mnist", "cifar10"):
        raise ValueError("dataset must be mnist, fashion_mnist or cifar10")
    if (config["experiment"] == "cifar10") != (dataset == "cifar10"):
        raise ValueError("CIFAR-10 requires experiment=cifar10 and dataset=cifar10")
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
    dataset_size = 50000 if dataset == "cifar10" else 60000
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


def train(config, root, output, device, download=False, make_plots=True):
    validate_config(config)
    torch.set_num_threads(config["threads"])
    destinations = [output / f"seed_{s}" / family for s in config["seeds"] for family in config["models"]]
    incomplete = [str(p) for p in destinations
                  if p.exists() and not (p / "complete.json").exists()]
    if incomplete:
        raise FileExistsError(
            f"Refusing to overwrite incomplete training runs: {incomplete}. "
            "Choose a new --output-dir or inspect the partial artifacts."
        )
    protocol = {k: v for k, v in config.items() if k not in ("models", "seeds")}
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different training protocol; choose a new --output-dir")
    training, validation, split = training_data(root, config, download)
    group = symmetry_group(config)
    actions = symmetry_actions(group)
    augmentation = augmentation_for_group(group)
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
            if (destination / "complete.json").exists():
                print(f"keeping completed {family} seed={seed}", flush=True)
                continue
            destination.mkdir(parents=True, exist_ok=False)
            seed_everything(seed)
            model, architecture = build_configured_model(family, config)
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
            initial = evaluate(model, val_loader, device, actions,
                               progress_desc=f"{family} s{seed} initial validation")
            write_json(destination / "initial_validation.json", initial)
            history, best = [], float("inf")
            for epoch in range(1, config["epochs"] + 1):
                start = time.monotonic()
                label = f"{family} s{seed} epoch {epoch}/{config['epochs']}"
                training_metrics = train_epoch(model, loader, optimizer, device, augmentation,
                                               augmentation_rng, progress_desc=f"{label} train")
                validation_metrics = evaluate(model, val_loader, device, actions,
                                              progress_desc=f"{label} validation")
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
                      f"inv={validation_metrics['invariance_error']:.2e} "
                      f"time={history[-1]['seconds']:.1f}s", flush=True)
            write_json(destination / "complete.json", {"epochs": config["epochs"], "best_validation_ce": best})
    if make_plots:
        plot(output)


def checkpoint_sha256(path):
    from common.runtime import artifact_path
    path = artifact_path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_branches(source, output, root, device, seeds, families,
                   branches=4, epochs=2, checkpoint_name="last.pt", download=False,
                   protocol_seeds=None, protocol_families=None):
    """Fine-tune fixed-epoch branches from completed common checkpoints."""
    if branches < 1 or epochs < 1:
        raise ValueError("branches and epochs must be positive")
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Need distinct base seeds")
    if set(families) - {"eq", "cnn"} or len(set(families)) != len(families):
        raise ValueError("families must contain distinct eq and/or cnn entries")
    source_split = json.loads((source / "split_indices.json").read_text())
    declared_seeds = seeds if protocol_seeds is None else protocol_seeds
    declared_families = families if protocol_families is None else protocol_families
    if not declared_seeds or len(set(declared_seeds)) != len(declared_seeds):
        raise ValueError("Protocol seeds must be distinct")
    if set(declared_families) - {"eq", "cnn"} or len(set(declared_families)) != len(declared_families):
        raise ValueError("Protocol families must contain distinct eq and/or cnn entries")
    if not set(seeds).issubset(declared_seeds) or not set(families).issubset(declared_families):
        raise ValueError("Executed seed/family shard must be contained in the declared protocol")
    preview_path = source / f"seed_{seeds[0]}" / families[0] / checkpoint_name
    if not preview_path.exists():
        raise FileNotFoundError(f"Missing base checkpoint: {preview_path}")
    preview = torch.load(preview_path, map_location="cpu", weights_only=True)
    validate_config(preview["config"])
    run_group = symmetry_group(preview["config"])
    run_protocol = dict(
        kind="same-base branches", source=str(source.resolve()), checkpoint=checkpoint_name,
        seeds=declared_seeds, families=declared_families, branches=branches, branch_epochs=epochs,
        optimizer="fresh Adam per branch",
        epoch_rng=f"deterministic independent shuffle and {run_group} streams",
    )
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != run_protocol:
        raise ValueError("Output directory contains a different branch protocol")
    write_json(protocol_file, run_protocol)

    for base_seed in seeds:
        for family in families:
            base_path = source / f"seed_{base_seed}" / family / checkpoint_name
            if not base_path.exists():
                raise FileNotFoundError(f"Missing base checkpoint: {base_path}")
            base = torch.load(base_path, map_location="cpu", weights_only=True)
            config = base["config"]
            validate_config(config)
            group = symmetry_group(config)
            if group != run_group:
                raise ValueError("Base checkpoints use different symmetry groups")
            actions = symmetry_actions(group)
            augmentation = augmentation_for_group(group)
            if base["seed"] != base_seed or base["family"] != family:
                raise ValueError(f"Checkpoint metadata mismatch: {base_path}")
            torch.set_num_threads(config["threads"])
            training, validation, split = training_data(root, config, download)
            if split != source_split:
                raise ValueError("Regenerated split differs from source split")
            val_loader = make_loader(validation, config, device, config["split_seed"])
            base_hash = checkpoint_sha256(base_path)

            for branch in range(branches):
                destination = output / f"seed_{base_seed}" / family / f"branch_{branch}"
                complete = destination / "complete.json"
                if complete.exists():
                    print(f"keeping completed {family} seed={base_seed} branch={branch}", flush=True)
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                branch_root = 10_000_000 + base_seed * 100_000 + branch * 1_000
                metadata = dict(
                    family=family, base_seed=base_seed, branch=branch,
                    branch_epochs=epochs, architecture=base["architecture"],
                    source_checkpoint=str(base_path.resolve()), source_checkpoint_sha256=base_hash,
                    source_epoch=base["epoch"], config=config,
                    branch_seeds={"shuffle_root": branch_root + 1,
                                  "augmentation_root": branch_root + 2},
                    environment=environment_info(device),
                )
                config_file = destination / "config.json"
                if config_file.exists() and json.loads(config_file.read_text()) != metadata:
                    raise ValueError(f"Existing branch metadata differs: {destination}")
                write_json(config_file, metadata)
                model, architecture = build_configured_model(family, config)
                if architecture != base["architecture"]:
                    raise ValueError("Reconstructed architecture differs from base checkpoint")
                model.load_state_dict(base["state_dict"], strict=True)
                model.to(device=device, dtype=torch.float32)
                optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                             weight_decay=config["weight_decay"])
                history_file = destination / "history.json"
                last_path = destination / "last.pt"
                history, start_epoch = [], 1
                if history_file.exists() or last_path.exists():
                    if not (history_file.exists() and last_path.exists()):
                        raise ValueError(f"Incomplete resume artifacts in {destination}")
                    history = json.loads(history_file.read_text())
                    resumed = torch.load(last_path, map_location="cpu", weights_only=True)
                    if resumed["source_checkpoint_sha256"] != base_hash:
                        raise ValueError("Base checkpoint changed since branch began")
                    model.load_state_dict(resumed["state_dict"], strict=True)
                    optimizer.load_state_dict(move_tensors(resumed["optimizer_state"], device))
                    start_epoch = resumed["branch_epoch"] + 1
                print(f"{family} seed={base_seed} branch={branch}: base epoch {base['epoch']}, "
                      f"resuming at branch epoch {start_epoch}/{epochs}, device={device}", flush=True)
                for epoch in range(start_epoch, epochs + 1):
                    label = f"{family} s{base_seed} b{branch} epoch {epoch}/{epochs}"
                    loader = make_loader(training, config, device, branch_root + 10 * epoch + 1, train=True)
                    augmentation_rng = torch.Generator().manual_seed(branch_root + 10 * epoch + 2)
                    started = time.monotonic()
                    training_metrics = train_epoch(
                        model, loader, optimizer, device, augmentation, augmentation_rng,
                        progress_desc=f"{label} train",
                    )
                    validation_metrics = evaluate(
                        model, val_loader, device, actions,
                        progress_desc=f"{label} validation",
                    )
                    history.append(dict(branch_epoch=epoch, seconds=time.monotonic() - started,
                                        train=training_metrics, validation=validation_metrics))
                    write_json(history_file, history)
                    save_checkpoint(last_path, model, dict(
                        **metadata, branch_epoch=epoch, validation=validation_metrics,
                        optimizer_state=move_tensors(optimizer.state_dict(), "cpu"),
                    ))
                    print(f"  branch epoch {epoch:02d}/{epochs} train CE={training_metrics['cross_entropy']:.4f} "
                          f"val CE={validation_metrics['cross_entropy']:.4f} "
                          f"acc={validation_metrics['accuracy']:.2%} "
                          f"inv={validation_metrics['invariance_error']:.2e} "
                          f"time={history[-1]['seconds']:.1f}s", flush=True)
                write_json(complete, dict(branch_epochs=epochs, final_validation=history[-1]["validation"]))


def interpolate_state_dict(left, right, alpha):
    """Linearly interpolate floating model values and require other values to agree."""
    if left.keys() != right.keys():
        raise ValueError("Endpoint state dictionaries have different keys")
    state = {}
    for key, left_value in left.items():
        right_value = right[key]
        if left_value.shape != right_value.shape or left_value.dtype != right_value.dtype:
            raise ValueError(f"Endpoint state mismatch for {key}")
        if left_value.is_floating_point() or left_value.is_complex():
            state[key] = torch.lerp(left_value, right_value, alpha)
        else:
            if not torch.equal(left_value, right_value):
                raise ValueError(f"Non-floating endpoint state differs for {key}")
            state[key] = left_value.clone()
    return state


def state_max_abs_difference(left, right):
    maximum = 0.0
    for key in left:
        if left[key].is_floating_point() or left[key].is_complex():
            maximum = max(maximum, (left[key] - right[key]).abs().max().item())
        elif not torch.equal(left[key], right[key]):
            return float("inf")
    return maximum


def interpolate_branches(source, output, root, device, seeds, families,
                         branches=4, steps=11, download=False):
    """Evaluate every same-base branch pair in both parameter-space directions."""
    if branches < 2 or steps < 2:
        raise ValueError("branches and interpolation steps must both be at least 2")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct base seeds")
    if set(families) - {"eq", "cnn"} or len(set(families)) != len(families):
        raise ValueError("families must contain distinct eq and/or cnn entries")
    alphas = [index / (steps - 1) for index in range(steps)]
    pairs = list(itertools.combinations(range(branches), 2))
    preview_path = source / f"seed_{seeds[0]}" / families[0] / "branch_0" / "last.pt"
    if not preview_path.exists():
        raise FileNotFoundError(f"Missing branch endpoint: {preview_path}")
    preview = torch.load(preview_path, map_location="cpu", weights_only=True)
    validate_config(preview["config"])
    run_group = symmetry_group(preview["config"])
    protocol = dict(
        kind="bidirectional linear interpolation of same-base branches",
        source=str(source.resolve()), seeds=seeds, families=families,
        branches=branches, pairs=[list(pair) for pair in pairs], alphas=alphas,
        checkpoint="last.pt", split="validation",
        state="all floating parameters and buffers; equal non-floating buffers copied",
        symmetry="A->B(alpha) compared with B->A(1-alpha)",
    )
    add_symmetry_protocol(protocol, run_group)
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different interpolation protocol")
    write_json(protocol_file, protocol)
    total = len(seeds) * len(families) * len(pairs) * 2 * steps
    completed = len(list(output.glob("seed_*/*/pair_*/*/step_*.json")))

    for base_seed in seeds:
        for family in families:
            endpoints, metadata = [], []
            for branch in range(branches):
                directory = source / f"seed_{base_seed}" / family / f"branch_{branch}"
                if not (directory / "complete.json").exists():
                    raise FileNotFoundError(f"Incomplete branch endpoint: {directory}")
                path = directory / "last.pt"
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if (payload["base_seed"], payload["family"], payload["branch"]) != (
                        base_seed, family, branch):
                    raise ValueError(f"Endpoint metadata mismatch: {path}")
                endpoints.append(payload["state_dict"])
                metadata.append((payload, checkpoint_sha256(path), path))
            if len({item[0]["source_checkpoint_sha256"] for item in metadata}) != 1:
                raise ValueError(f"Branches do not share one parent: seed={base_seed}, family={family}")
            config = metadata[0][0]["config"]
            validate_config(config)
            if symmetry_group(config) != run_group:
                raise ValueError("Branch checkpoints use different symmetry groups")
            if any(item[0]["config"] != config or
                   item[0]["architecture"] != metadata[0][0]["architecture"]
                   for item in metadata[1:]):
                raise ValueError("Branch configs or architectures differ")
            torch.set_num_threads(config["threads"])
            _, validation, _ = training_data(root, config, download)
            loader = make_loader(validation, config, device, config["split_seed"])
            model, architecture = build_configured_model(family, config)
            if architecture != metadata[0][0]["architecture"]:
                raise ValueError("Reconstructed architecture differs from endpoints")
            model.to(device=device, dtype=torch.float32)

            for branch_a, branch_b in pairs:
                pair_dir = output / f"seed_{base_seed}" / family / f"pair_{branch_a}_{branch_b}"
                pair_dir.mkdir(parents=True, exist_ok=True)
                write_json(pair_dir / "endpoints.json", {
                    "a": {"branch": branch_a, "path": str(metadata[branch_a][2].resolve()),
                          "sha256": metadata[branch_a][1]},
                    "b": {"branch": branch_b, "path": str(metadata[branch_b][2].resolve()),
                          "sha256": metadata[branch_b][1]},
                })
                directions = (("a_to_b", branch_a, branch_b),
                              ("b_to_a", branch_b, branch_a))
                for direction, start, end in directions:
                    (pair_dir / direction).mkdir(parents=True, exist_ok=True)
                    for index, alpha in enumerate(alphas):
                        result_file = pair_dir / direction / f"step_{index:02d}.json"
                        if result_file.exists():
                            continue
                        state = interpolate_state_dict(endpoints[start], endpoints[end], alpha)
                        model.load_state_dict(state, strict=True)
                        label = (f"{family} s{base_seed} {start}->{end} "
                                 f"alpha={alpha:.2f} [{completed + 1}/{total}]")
                        metrics = evaluate(model, loader, device,
                                           symmetry_actions(symmetry_group(config)),
                                           progress_desc=label)
                        write_json(result_file, dict(
                            family=family, base_seed=base_seed, pair=[branch_a, branch_b],
                            direction=direction, start_branch=start, end_branch=end,
                            step=index, alpha=alpha, start_weight=1.0 - alpha,
                            end_weight=alpha,
                            endpoint_sha256={"start": metadata[start][1],
                                             "end": metadata[end][1]},
                            metrics=metrics,
                        ))
                        completed += 1
                        write_json(output / "status.json", dict(
                            completed=completed, total=total, family=family,
                            base_seed=base_seed, pair=[branch_a, branch_b],
                            direction=direction, step=index, alpha=alpha,
                        ))
                        print(f"  {label}: CE={metrics['cross_entropy']:.5f} "
                              f"acc={metrics['accuracy']:.2%} "
                              f"inv={metrics['invariance_error']:.3e}", flush=True)

                forward = [json.loads((pair_dir / "a_to_b" / f"step_{i:02d}.json").read_text())
                           for i in range(steps)]
                reverse = [json.loads((pair_dir / "b_to_a" / f"step_{i:02d}.json").read_text())
                           for i in range(steps)]
                state_differences = []
                metric_differences = {key: [] for key in
                                      ("cross_entropy", "accuracy", "invariance_error")}
                for index, alpha in enumerate(alphas):
                    forward_state = interpolate_state_dict(endpoints[branch_a], endpoints[branch_b], alpha)
                    reverse_state = interpolate_state_dict(endpoints[branch_b], endpoints[branch_a],
                                                           1.0 - alpha)
                    state_differences.append(state_max_abs_difference(forward_state, reverse_state))
                    for key in metric_differences:
                        metric_differences[key].append(abs(
                            forward[index]["metrics"][key] -
                            reverse[steps - 1 - index]["metrics"][key]
                        ))
                write_json(pair_dir / "symmetry.json", dict(
                    comparison="a_to_b(alpha) versus b_to_a(1-alpha)",
                    max_state_abs_difference=max(state_differences),
                    max_metric_abs_difference={key: max(values)
                                               for key, values in metric_differences.items()},
                    state_abs_difference_by_alpha=state_differences,
                    metric_abs_difference_by_alpha=metric_differences,
                ))
    plot_interpolations(output)
    write_json(output / "complete.json", dict(completed=total, total=total))


def interpolate_independent(source, output, root, device, seeds, families,
                            branch=0, steps=11, download=False):
    """Interpolate matched endpoints descended from different initializations."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or steps < 2 or branch < 0:
        raise ValueError("Need distinct seeds, at least two steps, and a nonnegative branch")
    if set(families) - {"eq", "cnn"} or len(set(families)) != len(families):
        raise ValueError("families must contain distinct eq and/or cnn entries")
    alphas = [index / (steps - 1) for index in range(steps)]
    pairs = list(itertools.combinations(seeds, 2))
    preview_path = source / f"seed_{seeds[0]}" / families[0] / f"branch_{branch}" / "last.pt"
    if not preview_path.exists():
        raise FileNotFoundError(f"Missing endpoint: {preview_path}")
    preview = torch.load(preview_path, map_location="cpu", weights_only=True)
    validate_config(preview["config"])
    run_group = symmetry_group(preview["config"])
    protocol = dict(
        kind="bidirectional interpolation across independent initializations",
        source=str(source.resolve()), endpoint=f"branch_{branch}/last.pt",
        seeds=seeds, families=families, pairs=[list(pair) for pair in pairs],
        alphas=alphas, split="validation",
        state="all floating parameters and buffers; equal non-floating buffers copied",
        symmetry="seed A->B(alpha) compared with seed B->A(1-alpha)",
    )
    add_symmetry_protocol(protocol, run_group)
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different interpolation protocol")
    write_json(protocol_file, protocol)
    total = len(families) * len(pairs) * 2 * steps
    completed = len(list(output.glob("*/pair_*/*/step_*.json")))

    for family in families:
        endpoints, metadata = {}, {}
        for seed in seeds:
            directory = source / f"seed_{seed}" / family / f"branch_{branch}"
            if not (directory / "complete.json").exists():
                raise FileNotFoundError(f"Incomplete endpoint: {directory}")
            path = directory / "last.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (payload["base_seed"], payload["family"], payload["branch"]) != (
                    seed, family, branch):
                raise ValueError(f"Endpoint metadata mismatch: {path}")
            endpoints[seed] = payload["state_dict"]
            metadata[seed] = (payload, checkpoint_sha256(path), path)
        reference = metadata[seeds[0]][0]
        config = reference["config"]
        validate_config(config)
        if symmetry_group(config) != run_group:
            raise ValueError("Independent endpoints use different symmetry groups")
        protocol_config = {key: value for key, value in config.items()
                           if key not in ("models", "seeds")}
        for seed in seeds[1:]:
            payload = metadata[seed][0]
            compared = {key: value for key, value in payload["config"].items()
                        if key not in ("models", "seeds")}
            if compared != protocol_config or payload["architecture"] != reference["architecture"]:
                raise ValueError("Independent endpoint protocols or architectures differ")
            if payload["source_checkpoint_sha256"] == reference["source_checkpoint_sha256"]:
                raise ValueError("Endpoints unexpectedly share a parent checkpoint")
        torch.set_num_threads(config["threads"])
        _, validation, _ = training_data(root, config, download)
        loader = make_loader(validation, config, device, config["split_seed"])
        model, architecture = build_configured_model(family, config)
        if architecture != reference["architecture"]:
            raise ValueError("Reconstructed architecture differs from endpoints")
        model.to(device=device, dtype=torch.float32)

        for seed_a, seed_b in pairs:
            pair_dir = output / family / f"pair_{seed_a}_{seed_b}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            write_json(pair_dir / "endpoints.json", {
                "a": {"seed": seed_a, "branch": branch,
                      "path": str(metadata[seed_a][2].resolve()), "sha256": metadata[seed_a][1]},
                "b": {"seed": seed_b, "branch": branch,
                      "path": str(metadata[seed_b][2].resolve()), "sha256": metadata[seed_b][1]},
            })
            directions = (("a_to_b", seed_a, seed_b), ("b_to_a", seed_b, seed_a))
            for direction, start, end in directions:
                (pair_dir / direction).mkdir(parents=True, exist_ok=True)
                for index, alpha in enumerate(alphas):
                    result_file = pair_dir / direction / f"step_{index:02d}.json"
                    if result_file.exists():
                        continue
                    state = interpolate_state_dict(endpoints[start], endpoints[end], alpha)
                    model.load_state_dict(state, strict=True)
                    label = (f"{family} seed {start}->{end} alpha={alpha:.2f} "
                             f"[{completed + 1}/{total}]")
                    metrics = evaluate(
                        model, loader, device, symmetry_actions(symmetry_group(config)),
                        progress_desc=label)
                    write_json(result_file, dict(
                        family=family, pair=[seed_a, seed_b], direction=direction,
                        start_seed=start, end_seed=end, endpoint_branch=branch,
                        step=index, alpha=alpha, start_weight=1.0 - alpha, end_weight=alpha,
                        endpoint_sha256={"start": metadata[start][1], "end": metadata[end][1]},
                        metrics=metrics,
                    ))
                    completed += 1
                    write_json(output / "status.json", dict(
                        completed=completed, total=total, family=family,
                        pair=[seed_a, seed_b], direction=direction, step=index, alpha=alpha,
                    ))
                    print(f"  {label}: CE={metrics['cross_entropy']:.5f} "
                          f"acc={metrics['accuracy']:.2%} "
                          f"inv={metrics['invariance_error']:.3e}", flush=True)

            forward = [json.loads((pair_dir / "a_to_b" / f"step_{i:02d}.json").read_text())
                       for i in range(steps)]
            reverse = [json.loads((pair_dir / "b_to_a" / f"step_{i:02d}.json").read_text())
                       for i in range(steps)]
            state_differences = []
            metric_differences = {key: [] for key in
                                  ("cross_entropy", "accuracy", "invariance_error")}
            for index, alpha in enumerate(alphas):
                forward_state = interpolate_state_dict(endpoints[seed_a], endpoints[seed_b], alpha)
                reverse_state = interpolate_state_dict(endpoints[seed_b], endpoints[seed_a], 1.0 - alpha)
                state_differences.append(state_max_abs_difference(forward_state, reverse_state))
                for key in metric_differences:
                    metric_differences[key].append(abs(
                        forward[index]["metrics"][key] -
                        reverse[steps - 1 - index]["metrics"][key]
                    ))
            write_json(pair_dir / "symmetry.json", dict(
                comparison="a_to_b(alpha) versus b_to_a(1-alpha)",
                max_state_abs_difference=max(state_differences),
                max_metric_abs_difference={key: max(values)
                                           for key, values in metric_differences.items()},
            ))
    plot_independent_interpolations(output)
    write_json(output / "complete.json", dict(completed=total, total=total))


@torch.inference_mode()
def verify_aligned_endpoint(original_state, aligned_state, model_factory, loader, device,
                            actions=None):
    """Check that a parameter permutation preserves logits and output invariance."""
    original = model_factory().to(device=device, dtype=torch.float32)
    aligned = model_factory().to(device=device, dtype=torch.float32)
    original.load_state_dict(original_state, strict=True)
    aligned.load_state_dict(aligned_state, strict=True)
    # ESCNN materializes derived R2Conv `filter` buffers in eval mode. The
    # canonical training checkpoints omit them, so load before switching modes.
    original.eval()
    aligned.eval()
    max_logit_difference = 0.0
    max_probability_difference = 0.0
    invariance = [0.0, 0.0]
    count = 0
    actions = rotation_actions() if actions is None else actions
    for images, _ in loader:
        images = images.to(device)
        references = [None, None]
        for _, action in actions:
            logits = [original(action(images)), aligned(action(images))]
            probabilities = [value.softmax(-1) for value in logits]
            max_logit_difference = max(
                max_logit_difference, (logits[0] - logits[1]).abs().max().item())
            max_probability_difference = max(
                max_probability_difference,
                (probabilities[0] - probabilities[1]).abs().max().item())
            for index in range(2):
                if references[index] is None:
                    references[index] = probabilities[index]
                invariance[index] += (probabilities[index] - references[index]).square().sum().item()
        count += len(images)
    invariance = [value / (count * len(actions)) for value in invariance]
    result = dict(
        examples=count,
        max_logit_abs_difference=max_logit_difference,
        max_probability_abs_difference=max_probability_difference,
        tolerances=dict(
            max_logit_abs_difference=ALIGNMENT_MAX_LOGIT_DIFFERENCE,
            max_probability_abs_difference=ALIGNMENT_MAX_PROBABILITY_DIFFERENCE,
        ),
        original_invariance_error=invariance[0],
        aligned_invariance_error=invariance[1],
        invariance_error_abs_difference=abs(invariance[0] - invariance[1]),
    )
    labels = [label for label, _ in actions]
    if labels == ["0", "90", "180", "270"]:
        result["rotations"] = [0, 90, 180, 270]
    else:
        result["actions"] = labels
    if (max_logit_difference > ALIGNMENT_MAX_LOGIT_DIFFERENCE
            or max_probability_difference > ALIGNMENT_MAX_PROBABILITY_DIFFERENCE):
        raise RuntimeError(f"Alignment changed endpoint predictions: {result}")
    return result


def interpolate_aligned_independent(source, output, raw_output, root, device, seeds,
                                    families, branch=0, steps=11, download=False):
    """Weight-match independent endpoints, verify them, then interpolate both ways."""
    from experiments.mnist.alignment import align_state_dict

    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or steps < 2 or branch < 0:
        raise ValueError("Need distinct seeds, at least two steps, and a nonnegative branch")
    if set(families) - {"eq", "cnn"} or len(set(families)) != len(families):
        raise ValueError("families must contain distinct eq and/or cnn entries")
    alphas = [index / (steps - 1) for index in range(steps)]
    pairs = list(itertools.combinations(seeds, 2))
    preview_path = source / f"seed_{seeds[0]}" / families[0] / f"branch_{branch}" / "last.pt"
    if not preview_path.exists():
        raise FileNotFoundError(f"Missing endpoint: {preview_path}")
    preview = torch.load(preview_path, map_location="cpu", weights_only=True)
    validate_config(preview["config"])
    run_group = symmetry_group(preview["config"])
    protocol = dict(
        kind="weight-matched bidirectional interpolation across independent initializations",
        alignment="coordinate-ascent Hungarian weight matching",
        eq_permutation_unit="complete regular-representation field",
        source=str(source.resolve()), raw_output=str(raw_output.resolve()),
        endpoint=f"branch_{branch}/last.pt", seeds=seeds, families=families,
        pairs=[list(pair) for pair in pairs], alphas=alphas, split="validation",
    )
    add_symmetry_protocol(protocol, run_group)
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different aligned interpolation protocol")
    write_json(protocol_file, protocol)
    total = len(families) * len(pairs) * 2 * steps
    completed = len(list(output.glob("*/pair_*/*/step_*.json")))

    for family in families:
        endpoints, metadata = {}, {}
        for seed in seeds:
            directory = source / f"seed_{seed}" / family / f"branch_{branch}"
            if not (directory / "complete.json").exists():
                raise FileNotFoundError(f"Incomplete endpoint: {directory}")
            path = directory / "last.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (payload["base_seed"], payload["family"], payload["branch"]) != (
                    seed, family, branch):
                raise ValueError(f"Endpoint metadata mismatch: {path}")
            endpoints[seed] = payload["state_dict"]
            metadata[seed] = (payload, checkpoint_sha256(path), path)
        reference = metadata[seeds[0]][0]
        config = reference["config"]
        validate_config(config)
        if symmetry_group(config) != run_group:
            raise ValueError("Independent endpoints use different symmetry groups")
        protocol_config = {key: value for key, value in config.items()
                           if key not in ("models", "seeds")}
        for seed in seeds[1:]:
            payload = metadata[seed][0]
            compared = {key: value for key, value in payload["config"].items()
                        if key not in ("models", "seeds")}
            if compared != protocol_config or payload["architecture"] != reference["architecture"]:
                raise ValueError("Independent endpoint protocols or architectures differ")
            if payload["source_checkpoint_sha256"] == reference["source_checkpoint_sha256"]:
                raise ValueError("Endpoints unexpectedly share a parent checkpoint")
        torch.set_num_threads(config["threads"])
        _, validation, _ = training_data(root, config, download)
        loader = make_loader(validation, config, device, config["split_seed"])

        def model_factory():
            model, architecture = build_configured_model(family, config)
            if architecture != reference["architecture"]:
                raise ValueError("Reconstructed architecture differs from endpoints")
            return model

        model = model_factory().to(device=device, dtype=torch.float32)
        for seed_a, seed_b in pairs:
            pair_dir = output / family / f"pair_{seed_a}_{seed_b}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            alignment_file = pair_dir / "alignment.json"
            aligned_b, alignment = align_state_dict(
                endpoints[seed_a], endpoints[seed_b], model, family)
            if alignment_file.exists():
                previous = json.loads(alignment_file.read_text())
                expected_hashes = {"reference": metadata[seed_a][1],
                                   "aligned": metadata[seed_b][1]}
                if previous["endpoint_sha256"] != expected_hashes:
                    raise ValueError(f"Endpoints changed since alignment: {pair_dir}")
                if previous["alignment"] != alignment:
                    raise ValueError(f"Recomputed alignment differs: {pair_dir}")
            else:
                verification = verify_aligned_endpoint(
                    endpoints[seed_b], aligned_b, model_factory, loader, device,
                    symmetry_actions(symmetry_group(config)))
                write_json(alignment_file, dict(
                    reference_seed=seed_a, aligned_seed=seed_b,
                    endpoint_sha256={"reference": metadata[seed_a][1],
                                     "aligned": metadata[seed_b][1]},
                    alignment=alignment, verification=verification,
                ))
            aligned = {seed_a: endpoints[seed_a], seed_b: aligned_b}
            directions = (("a_to_b", seed_a, seed_b), ("b_to_a", seed_b, seed_a))
            for direction, start, end in directions:
                direction_dir = pair_dir / direction
                direction_dir.mkdir(parents=True, exist_ok=True)
                for index, alpha in enumerate(alphas):
                    result_file = direction_dir / f"step_{index:02d}.json"
                    if result_file.exists():
                        continue
                    state = interpolate_state_dict(aligned[start], aligned[end], alpha)
                    model.load_state_dict(state, strict=True)
                    label = (f"aligned {family} seed {start}->{end} alpha={alpha:.2f} "
                             f"[{completed + 1}/{total}]")
                    metrics = evaluate(
                        model, loader, device, symmetry_actions(symmetry_group(config)),
                        progress_desc=label)
                    write_json(result_file, dict(
                        family=family, pair=[seed_a, seed_b], direction=direction,
                        start_seed=start, end_seed=end, endpoint_branch=branch,
                        step=index, alpha=alpha, start_weight=1.0 - alpha,
                        end_weight=alpha, alignment_reference_seed=seed_a,
                        metrics=metrics,
                    ))
                    completed += 1
                    write_json(output / "status.json", dict(
                        completed=completed, total=total, family=family,
                        pair=[seed_a, seed_b], direction=direction, step=index, alpha=alpha,
                    ))
                    print(f"  {label}: CE={metrics['cross_entropy']:.5f} "
                          f"acc={metrics['accuracy']:.2%} "
                          f"inv={metrics['invariance_error']:.3e}", flush=True)
            forward = [json.loads((pair_dir / "a_to_b" / f"step_{i:02d}.json").read_text())
                       for i in range(steps)]
            reverse = [json.loads((pair_dir / "b_to_a" / f"step_{i:02d}.json").read_text())
                       for i in range(steps)]
            state_differences = []
            metric_differences = {key: [] for key in
                                  ("cross_entropy", "accuracy", "invariance_error")}
            for index, alpha in enumerate(alphas):
                forward_state = interpolate_state_dict(aligned[seed_a], aligned[seed_b], alpha)
                reverse_state = interpolate_state_dict(aligned[seed_b], aligned[seed_a], 1.0 - alpha)
                state_differences.append(state_max_abs_difference(forward_state, reverse_state))
                for key in metric_differences:
                    metric_differences[key].append(abs(
                        forward[index]["metrics"][key] -
                        reverse[steps - 1 - index]["metrics"][key]
                    ))
            write_json(pair_dir / "symmetry.json", dict(
                comparison="aligned a_to_b(alpha) versus b_to_a(1-alpha)",
                max_state_abs_difference=max(state_differences),
                max_metric_abs_difference={key: max(values)
                                           for key, values in metric_differences.items()},
            ))
    plot_independent_interpolations(output)
    plot_independent_interpolations(raw_output)
    compare_raw_and_aligned(raw_output, output)
    write_json(output / "complete.json", dict(completed=total, total=total))


def compare_raw_and_aligned(raw_output, aligned_output):
    """Write a direct raw/aligned grouped comparison without changing raw artifacts."""
    raw_file = raw_output / "grouped_summary.json"
    aligned_file = aligned_output / "grouped_summary.json"
    if not raw_file.exists():
        raise FileNotFoundError(f"Missing raw comparison summary: {raw_file}")
    raw = json.loads(raw_file.read_text())
    aligned = json.loads(aligned_file.read_text())
    records = []
    for aligned_row in aligned:
        match = next((row for row in raw
                      if row["family"] == aligned_row["family"]
                      and row["direction"] == aligned_row["direction"]
                      and abs(row["alpha"] - aligned_row["alpha"]) < 1e-12), None)
        if match is None:
            raise ValueError("Raw and aligned summaries use different grids")
        records.append(dict(
            family=aligned_row["family"], direction=aligned_row["direction"],
            alpha=aligned_row["alpha"], raw=match, aligned=aligned_row,
        ))
    write_json(aligned_output / "raw_vs_aligned.json", records)

    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ("cross_entropy", "accuracy", "invariance_error")
    titles = {"cross_entropy": "Validation cross-entropy",
              "accuracy": "Validation accuracy",
              "invariance_error": "Output invariance error"}
    colors = {"eq": "C0", "cnn": "C1"}
    for direction in ("a_to_b", "b_to_a"):
        figure, axes = plt.subplots(1, 3, figsize=(14, 4))
        for axis, metric in zip(axes, metrics):
            for family in ("eq", "cnn"):
                selected = [row for row in records if row["family"] == family
                            and row["direction"] == direction]
                for condition, linestyle in (("raw", "--"), ("aligned", "-")):
                    means = [row[condition][f"{metric}_mean"] for row in selected]
                    deviations = [row[condition][f"{metric}_sd"] for row in selected]
                    alphas = [row["alpha"] for row in selected]
                    axis.plot(alphas, means, color=colors[family], linestyle=linestyle,
                              marker="o" if condition == "aligned" else None,
                              label=f"{family.upper()} {condition}")
                    axis.fill_between(alphas,
                                      [mean - sd for mean, sd in zip(means, deviations)],
                                      [mean + sd for mean, sd in zip(means, deviations)],
                                      color=colors[family], alpha=0.10)
            axis.set(title=titles[metric], xlabel=f"Alpha ({direction.replace('_', ' ')})")
            axis.grid(alpha=0.2)
        axes[2].set_yscale("log")
        axes[0].legend(fontsize=8)
        figure.suptitle("Independent initializations: raw versus weight-matched, mean ± SD")
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(aligned_output / f"raw_vs_aligned_{direction}.png", dpi=180)
        plt.close(figure)


def zip_independent(source, output, root, device, seeds, families, branch=0,
                    calibration_examples=1024, recalibration_examples=4096,
                    samples_per_batch=4096, alpha=0.3, beta=0.125,
                    download=False, pairing="all"):
    """Merge independent endpoints with activation-based, structure-safe ZipIt."""
    import statistics

    from experiments.mnist.alignment import layer_specs
    from experiments.mnist.zipit import (collect_correlations, match_zipit,
                                         merge_state_dicts,
                                         recalibrate_batch_norm)

    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or branch < 0:
        raise ValueError("Need distinct seeds and a nonnegative branch")
    if set(families) - {"eq", "cnn"} or len(set(families)) != len(families):
        raise ValueError("families must contain distinct eq and/or cnn entries")
    if calibration_examples < 2 or recalibration_examples < 2 or samples_per_batch < 1:
        raise ValueError("Calibration sizes must be at least two and sample cap positive")
    if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
        raise ValueError("ZipIt alpha and beta must lie in [0, 1]")
    pairs = independent_seed_pairs(seeds, pairing)
    preview_path = source / f"seed_{seeds[0]}" / families[0] / f"branch_{branch}" / "last.pt"
    if not preview_path.exists():
        raise FileNotFoundError(f"Missing endpoint: {preview_path}")
    preview = torch.load(preview_path, map_location="cpu", weights_only=True)
    run_group = symmetry_group(preview["config"])
    protocol = dict(
        kind="activation-based ZipIt merging across independent initializations",
        source=str(source.resolve()), endpoint=f"branch_{branch}/last.pt",
        seeds=seeds, families=families, pairing=pairing,
        pairs=[list(pair) for pair in pairs],
        calibration_split="training", calibration_examples=calibration_examples,
        activation_samples_per_batch=samples_per_batch,
        batch_norm_recalibration_examples=recalibration_examples,
        alpha=alpha, beta=beta,
        cnn_unit="channel", eq_unit=f"complete {run_group} regular-representation field",
        merged_width="same as one endpoint", evaluation_split="validation",
    )
    add_symmetry_protocol(protocol, run_group, field="calibration_rotations")
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different ZipIt protocol")
    write_json(protocol_file, protocol)

    all_results = []
    for family in families:
        endpoints, metadata = {}, {}
        for seed in seeds:
            directory = source / f"seed_{seed}" / family / f"branch_{branch}"
            path = directory / "last.pt"
            if not (directory / "complete.json").exists() or not path.exists():
                raise FileNotFoundError(f"Incomplete endpoint: {directory}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (payload["base_seed"], payload["family"], payload["branch"]) != (
                    seed, family, branch):
                raise ValueError(f"Endpoint metadata mismatch: {path}")
            endpoints[seed] = payload["state_dict"]
            metadata[seed] = (payload, checkpoint_sha256(path), path)
        reference = metadata[seeds[0]][0]
        config = reference["config"]
        validate_config(config)
        if symmetry_group(config) != run_group:
            raise ValueError("Model families use different symmetry-group protocols")
        actions = symmetry_actions(run_group)
        input_actions = [action for _, action in actions]
        protocol_config = {key: value for key, value in config.items()
                           if key not in ("models", "seeds")}
        for seed in seeds[1:]:
            payload = metadata[seed][0]
            compared = {key: value for key, value in payload["config"].items()
                        if key not in ("models", "seeds")}
            if compared != protocol_config or payload["architecture"] != reference["architecture"]:
                raise ValueError("Independent endpoint protocols or architectures differ")
        torch.set_num_threads(config["threads"])
        training, validation, _ = training_data(root, config, download)
        required = max(calibration_examples, recalibration_examples)
        if required > len(training):
            raise ValueError(f"Requested {required} calibration examples from {len(training)}")
        generator = torch.Generator().manual_seed(config["split_seed"] + 314159)
        indices = torch.randperm(len(training), generator=generator)[:required].tolist()
        calibration = Subset(training, indices)
        calibration_loader = make_loader(
            calibration, config, device, config["split_seed"] + 314159)
        validation_loader = make_loader(
            validation, config, device, config["split_seed"])

        for seed_a, seed_b in pairs:
            pair_dir = output / family / f"pair_{seed_a}_{seed_b}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            result_file = pair_dir / "metrics.json"
            checkpoint_file = pair_dir / "merged.pt"
            matching_file = pair_dir / "matching.json"
            if result_file.exists() and checkpoint_file.exists() and matching_file.exists():
                all_results.append(json.loads(result_file.read_text()))
                continue

            models = []
            architecture = None
            for seed in (seed_a, seed_b):
                model, current_architecture = build_configured_model(family, config)
                if current_architecture != reference["architecture"]:
                    raise ValueError("Reconstructed architecture differs from endpoints")
                model.load_state_dict(endpoints[seed], strict=True)
                model.to(device=device, dtype=torch.float32).eval()
                models.append(model)
                architecture = current_architecture
            specs, _ = layer_specs(models[0], family)
            correlations, calibrated = collect_correlations(
                models, family, [spec.units for spec in specs], calibration_loader,
                device, calibration_examples, samples_per_batch, rotations=True,
                input_actions=input_actions,
            )
            maps = [match_zipit(value, alpha, beta) for value in correlations]
            merged_state = merge_state_dicts(
                endpoints[seed_a], endpoints[seed_b], models[0], family, maps)
            merged_model, merged_architecture = build_configured_model(family, config)
            if merged_architecture != architecture:
                raise ValueError("Merged architecture differs from endpoints")
            merged_model.load_state_dict(merged_state, strict=True)
            merged_model.to(device=device, dtype=torch.float32)
            recalibrated = recalibrate_batch_norm(
                merged_model, calibration_loader, device, recalibration_examples,
                rotations=True,
                input_actions=input_actions,
            )
            metrics = evaluate(
                merged_model, validation_loader, device, actions,
                progress_desc=f"ZipIt {family} seeds {seed_a}+{seed_b}",
            )
            matching = dict(
                family=family, pair=[seed_a, seed_b], calibration_examples=calibrated,
                recalibration_examples=recalibrated,
                endpoint_sha256={"a": metadata[seed_a][1], "b": metadata[seed_b][1]},
                layers=[dict(
                    layer=index, weight=spec.weight, units=spec.units,
                    correlation_min=float(correlation.min()),
                    correlation_mean=float(correlation.mean()),
                    correlation_max=float(correlation.max()),
                    **zip_map.metadata,
                ) for index, (spec, correlation, zip_map) in enumerate(
                    zip(specs, correlations, maps))],
            )
            write_json(matching_file, matching)
            result = dict(family=family, pair=[seed_a, seed_b], method="zipit",
                          metrics=metrics)
            write_json(result_file, result)
            save_checkpoint(checkpoint_file, merged_model, dict(
                config=config, family=family, seed=seed_a, architecture=architecture,
                merge_method="activation-based ZipIt",
                merged_seeds=[seed_a, seed_b], endpoint_branch=branch,
                endpoint_sha256=matching["endpoint_sha256"],
                matching_file=str(matching_file.resolve()),
                environment=environment_info(device),
            ))
            all_results.append(result)
            print(f"ZipIt {family} {seed_a}+{seed_b}: "
                  f"CE={metrics['cross_entropy']:.5f} acc={metrics['accuracy']:.2%} "
                  f"inv={metrics['invariance_error']:.3e}", flush=True)

    metrics = ("cross_entropy", "accuracy", "invariance_error")
    summary = []
    for family in families:
        rows = [row["metrics"] for row in all_results if row["family"] == family]
        summary.append(dict(
            family=family, pairs=len(rows),
            **{f"{metric}_{stat}": number
               for metric in metrics
               for stat, number in (
                   ("mean", statistics.mean(row[metric] for row in rows)),
                   ("sd", statistics.stdev(row[metric] for row in rows)
                    if len(rows) > 1 else 0.0),
                   ("min", min(row[metric] for row in rows)),
                   ("max", max(row[metric] for row in rows)),
               )},
        ))
    write_json(output / "summary.json", summary)
    write_json(output / "complete.json", dict(completed=len(all_results),
                                                total=len(families) * len(pairs)))


def compare_eq_zipit_variants(source, output, root, device, seeds, branch=0,
                              calibration_examples=1024,
                              recalibration_examples=4096,
                              samples_per_batch=512, alpha=0.3, beta=0.125,
                              download=False, pairing="all"):
    """Compare group-aware and unconstrained-channel ZipIt on EQ models."""
    import statistics

    from experiments.mnist.zipit import (collect_correlations, match_zipit,
                                         recalibrate_batch_norm)
    from experiments.mnist.finite_group import planar_group
    from experiments.mnist.zipit_eq import (collect_regular_correlations,
                                            expand_equivariant_model,
                                            match_regular_zipit,
                                            merge_expanded_models)

    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or branch < 0:
        raise ValueError("Need distinct seeds and a nonnegative branch")
    if calibration_examples < 2 or recalibration_examples < 2 or samples_per_batch < 1:
        raise ValueError("Calibration sizes must be at least two and sample cap positive")
    if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
        raise ValueError("ZipIt alpha and beta must lie in [0, 1]")
    pairs = independent_seed_pairs(seeds, pairing)
    variants = ("phase_equivariant", "basic_channel")
    preview_path = source / f"seed_{seeds[0]}" / "eq" / f"branch_{branch}" / "last.pt"
    if not preview_path.exists():
        raise FileNotFoundError(f"Missing endpoint: {preview_path}")
    preview = torch.load(preview_path, map_location="cpu", weights_only=True)
    run_group_name = symmetry_group(preview["config"])
    group = planar_group(run_group_name)
    actions = symmetry_actions(run_group_name)
    input_actions = [action for _, action in actions]
    protocol = dict(
        kind=("C4 phase-aware versus unconstrained-channel ZipIt"
              if run_group_name == "C4" else
              f"{run_group_name} group-aware versus unconstrained-channel ZipIt"),
        source=str(source.resolve()), endpoint=f"branch_{branch}/last.pt",
        seeds=seeds, pairing=pairing, pairs=[list(pair) for pair in pairs],
        variants=list(variants),
        calibration_split="training", calibration_examples=calibration_examples,
        activation_samples_per_batch=samples_per_batch,
        batch_norm_recalibration_examples=recalibration_examples,
        alpha=alpha, beta=beta, evaluation_split="validation",
        phase_equivariant=("complete regular fields with learned C4 cyclic phases"
                           if run_group_name == "C4" else
                           f"complete regular fields with learned relative {run_group_name} elements"),
        basic_channel="unconstrained orientation channels with approximate pooled head map",
    )
    add_symmetry_protocol(protocol, run_group_name, field="calibration_rotations")
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory contains a different EQ ZipIt protocol")
    write_json(protocol_file, protocol)

    endpoints, metadata = {}, {}
    for seed in seeds:
        directory = source / f"seed_{seed}" / "eq" / f"branch_{branch}"
        path = directory / "last.pt"
        if not (directory / "complete.json").exists() or not path.exists():
            raise FileNotFoundError(f"Incomplete endpoint: {directory}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["base_seed"], payload["family"], payload["branch"]) != (
                seed, "eq", branch):
            raise ValueError(f"Endpoint metadata mismatch: {path}")
        endpoints[seed] = payload["state_dict"]
        metadata[seed] = (payload, checkpoint_sha256(path), path)
    reference = metadata[seeds[0]][0]
    config = reference["config"]
    validate_config(config)
    if symmetry_group(config) != run_group_name:
        raise ValueError("Preview and endpoint symmetry groups differ")
    protocol_config = {key: value for key, value in config.items()
                       if key not in ("models", "seeds")}
    for seed in seeds[1:]:
        payload = metadata[seed][0]
        compared = {key: value for key, value in payload["config"].items()
                    if key not in ("models", "seeds")}
        if compared != protocol_config or payload["architecture"] != reference["architecture"]:
            raise ValueError("Independent endpoint protocols or architectures differ")

    torch.set_num_threads(config["threads"])
    training, validation, _ = training_data(root, config, download)
    required = max(calibration_examples, recalibration_examples)
    if required > len(training):
        raise ValueError(f"Requested {required} calibration examples from {len(training)}")
    generator = torch.Generator().manual_seed(config["split_seed"] + 271828)
    indices = torch.randperm(len(training), generator=generator)[:required].tolist()
    calibration = Subset(training, indices)
    calibration_loader = make_loader(
        calibration, config, device, config["split_seed"] + 271828)
    validation_loader = make_loader(validation, config, device, config["split_seed"])
    all_results = []

    for seed_a, seed_b in pairs:
        pair_dir = output / f"pair_{seed_a}_{seed_b}"
        pair_dir.mkdir(parents=True, exist_ok=True)
        completed = all((pair_dir / variant / "metrics.json").exists()
                        and (pair_dir / variant / "merged.pt").exists()
                        for variant in variants)
        if completed:
            all_results.extend(json.loads(
                (pair_dir / variant / "metrics.json").read_text()) for variant in variants)
            continue

        original_models = []
        architecture = None
        for seed in (seed_a, seed_b):
            model, current_architecture = build_configured_model("eq", config)
            if current_architecture != reference["architecture"]:
                raise ValueError("Reconstructed architecture differs from endpoints")
            model.load_state_dict(endpoints[seed], strict=True)
            model.eval()
            original_models.append(model)
            architecture = current_architecture
        tied_models = [expand_equivariant_model(model, True).to(device).eval()
                       for model in original_models]
        basic_models = [expand_equivariant_model(model, False).to(device).eval()
                        for model in original_models]

        phase_correlations, phase_hidden_correlation, calibrated = collect_regular_correlations(
            tied_models, calibration_loader, device, calibration_examples,
            group, input_actions, samples_per_batch,
        )
        module_names = [*(f"relus.{index}" for index in range(6)), "fully_net.2"]
        basic_units = [*(group.order * field for field in basic_models[0].fields), 64]
        basic_correlations, _ = collect_correlations(
            basic_models, "cnn", basic_units, calibration_loader, device,
            calibration_examples, samples_per_batch, rotations=True,
            module_names=module_names, input_actions=input_actions,
        )
        phase_maps = [match_regular_zipit(value, group, alpha, beta)
                      for value in phase_correlations]
        phase_hidden_map = match_zipit(phase_hidden_correlation, alpha, beta)
        basic_maps = [match_zipit(value, alpha, beta) for value in basic_correlations]

        merged_models = {
            "phase_equivariant": merge_expanded_models(
                tied_models[0], tied_models[1], phase_maps, phase_hidden_map, True),
            "basic_channel": merge_expanded_models(
                basic_models[0], basic_models[1], basic_maps[:6], basic_maps[6], False),
        }
        diagnostics = {
            "phase_equivariant": dict(
                layers=[dict(
                    layer=index, fields=tied_models[0].fields[index],
                    fixed_phase_correlation_mean=float(correlation[0].mean()),
                    best_phase_correlation_mean=float(correlation.max(0).values.mean()),
                    **zip_map.metadata,
                ) for index, (correlation, zip_map) in enumerate(
                    zip(phase_correlations, phase_maps))],
                hidden=phase_hidden_map.metadata,
            ),
            "basic_channel": dict(
                layers=[dict(layer=index, channels=basic_units[index],
                             correlation_mean=float(correlation.mean()),
                             **zip_map.metadata)
                        for index, (correlation, zip_map) in enumerate(
                            zip(basic_correlations[:6], basic_maps[:6]))],
                hidden=basic_maps[6].metadata,
            ),
        }

        for variant, merged_model in merged_models.items():
            destination = pair_dir / variant
            destination.mkdir(parents=True, exist_ok=True)
            recalibrated = recalibrate_batch_norm(
                merged_model, calibration_loader, device, recalibration_examples,
                rotations=True,
                input_actions=input_actions,
            )
            metrics = evaluate(
                merged_model, validation_loader, device, actions,
                progress_desc=f"{variant} EQ seeds {seed_a}+{seed_b}",
            )
            matching = dict(
                variant=variant, pair=[seed_a, seed_b],
                calibration_examples=calibrated,
                recalibration_examples=recalibrated,
                endpoint_sha256={"a": metadata[seed_a][1], "b": metadata[seed_b][1]},
                **diagnostics[variant],
            )
            write_json(destination / "matching.json", matching)
            result = dict(family="eq", variant=variant, pair=[seed_a, seed_b],
                          metrics=metrics)
            write_json(destination / "metrics.json", result)
            checkpoint = dict(
                state_dict={key: value.detach().cpu().clone()
                            for key, value in merged_model.state_dict().items()},
                fields=list(merged_model.fields),
                group_order=merged_model.group_order,
                group=run_group_name,
                tied_batch_norm=merged_model.tied_batch_norm,
                family="eq", variant=variant, merged_seeds=[seed_a, seed_b],
                endpoint_branch=branch, config=config, architecture=architecture,
                endpoint_sha256=matching["endpoint_sha256"],
                environment=environment_info(device),
            )
            checkpoint_path = destination / "merged.pt"
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            all_results.append(result)
            print(f"{variant} EQ {seed_a}+{seed_b}: "
                  f"CE={metrics['cross_entropy']:.5f} acc={metrics['accuracy']:.2%} "
                  f"inv={metrics['invariance_error']:.3e}", flush=True)

    metrics = ("cross_entropy", "accuracy", "invariance_error",
               "max_logit_rotation_error")
    summary = []
    for variant in variants:
        rows = [row["metrics"] for row in all_results if row["variant"] == variant]
        summary.append(dict(
            family="eq", variant=variant, pairs=len(rows),
            **{f"{metric}_{stat}": number
               for metric in metrics
               for stat, number in (
                   ("mean", statistics.mean(row[metric] for row in rows)),
                   ("sd", statistics.stdev(row[metric] for row in rows)
                    if len(rows) > 1 else 0.0),
                   ("min", min(row[metric] for row in rows)),
                   ("max", max(row[metric] for row in rows)),
               )},
        ))
    write_json(output / "summary.json", summary)
    write_json(output / "complete.json", dict(completed=len(all_results),
                                                total=len(variants) * len(pairs)))
    plot_eq_zipit_variants(output, all_results, run_group_name)


def project_unconstrained_zipit(source, output, root, device,
                                recalibration_examples=4096, download=False):
    """Project saved unconstrained-channel ZipIt merges onto the G-equivariant subspace."""
    import statistics

    from experiments.mnist.finite_group import planar_group
    from experiments.mnist.models import KERNELS, PADDINGS
    from experiments.mnist.zipit import recalibrate_batch_norm
    from experiments.mnist.zipit_eq import (ExpandedEquivariantCNN,
                                            project_expanded_model_to_equivariant)

    if recalibration_examples < 2:
        raise ValueError("BatchNorm recalibration requires at least two examples")
    source_protocol_path = source / "protocol.json"
    if not source_protocol_path.exists():
        raise FileNotFoundError(f"Missing source protocol: {source_protocol_path}")
    source_protocol = json.loads(source_protocol_path.read_text())
    if "basic_channel" not in source_protocol.get("variants", []):
        raise ValueError("Source does not contain the unconstrained-channel control")
    pairs = [tuple(pair) for pair in source_protocol["pairs"]]
    if not pairs:
        raise ValueError("Source protocol contains no pairs")

    first_path = source / f"pair_{pairs[0][0]}_{pairs[0][1]}" / "basic_channel" / "merged.pt"
    if not first_path.exists():
        raise FileNotFoundError(f"Missing unconstrained checkpoint: {first_path}")
    first = torch.load(first_path, map_location="cpu", weights_only=True)
    config = first["config"]
    validate_config(config)
    group_name = first.get("group", symmetry_group(config)).upper()
    group = planar_group(group_name)
    # The original C4 ZipIt checkpoints predate explicit group metadata.  They
    # are nevertheless unambiguous: the experiment protocol/config selects C4
    # and their expanded channel count uses the regular representation of C4.
    if (first.get("group_order", group.order) != group.order
            or first.get("tied_batch_norm", True)):
        raise ValueError("Source checkpoint is not an untied regular-channel merge")
    actions = symmetry_actions(group_name)
    input_actions = [action for _, action in actions]

    protocol = dict(
        kind="post-hoc projection of unconstrained-channel ZipIt",
        source=str(source.resolve()),
        source_protocol_sha256=checkpoint_sha256(source_protocol_path),
        source_variant="basic_channel",
        output_variant="projected_channel",
        group=group_name,
        pairs=[list(pair) for pair in pairs],
        projection=("Reynolds average of every dense convolution kernel over the "
                    "finite regular group"),
        batch_norm="average learned orientation parameters, then recalibrate tied statistics",
        recalibration_examples=recalibration_examples,
        evaluation_split="validation",
    )
    add_symmetry_protocol(protocol, group_name, field="recalibration_rotations")
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory contains a different projection protocol")
    write_json(protocol_path, protocol)

    torch.set_num_threads(config["threads"])
    training, validation, _ = training_data(root, config, download)
    original_required = max(
        source_protocol.get("calibration_examples", 0),
        source_protocol.get("batch_norm_recalibration_examples", 0),
        recalibration_examples,
    )
    if original_required > len(training):
        raise ValueError(
            f"Requested {original_required} calibration examples from {len(training)}")
    generator = torch.Generator().manual_seed(config["split_seed"] + 271828)
    indices = torch.randperm(len(training), generator=generator)[:original_required].tolist()
    calibration = Subset(training, indices)
    calibration_loader = make_loader(
        calibration, config, device, config["split_seed"] + 271828)
    validation_loader = make_loader(validation, config, device, config["split_seed"])

    results = []
    comparison = []
    for seed_a, seed_b in pairs:
        source_dir = source / f"pair_{seed_a}_{seed_b}" / "basic_channel"
        source_checkpoint = source_dir / "merged.pt"
        source_metrics = source_dir / "metrics.json"
        if not source_checkpoint.exists() or not source_metrics.exists():
            raise FileNotFoundError(f"Incomplete unconstrained merge: {source_dir}")
        destination = output / f"pair_{seed_a}_{seed_b}" / "projected_channel"
        metrics_path = destination / "metrics.json"
        checkpoint_path = destination / "merged.pt"
        if metrics_path.exists() and checkpoint_path.exists():
            result = json.loads(metrics_path.read_text())
            results.append(result)
            comparison.append(json.loads(source_metrics.read_text()))
            phase_metrics = source / f"pair_{seed_a}_{seed_b}" / "phase_equivariant" / "metrics.json"
            comparison.append(json.loads(phase_metrics.read_text()))
            comparison.append(result)
            continue

        payload = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        if (payload.get("variant"), payload.get("group", group_name),
                payload.get("group_order", group.order),
                payload.get("tied_batch_norm")) != (
                "basic_channel", group_name, group.order, False):
            raise ValueError(f"Unexpected unconstrained checkpoint metadata: {source_checkpoint}")
        model = ExpandedEquivariantCNN(
            payload["fields"], KERNELS, PADDINGS, tied_batch_norm=False,
            group_order=group.order,
        )
        # ESCNN materializes these fixed buffers only when the source model is
        # expanded.  The lightweight constructor intentionally starts with
        # empty placeholders, so restore their checkpoint shapes before the
        # strict state-dict load.
        for name in ("mask", "pool1_filter", "pool2_filter", "pool3_filter"):
            setattr(model, name, payload["state_dict"][name].detach().clone())
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device).eval()
        projected, diagnostics = project_expanded_model_to_equivariant(model, group)
        projected.to(device).eval()
        recalibrated = recalibrate_batch_norm(
            projected, calibration_loader, device, recalibration_examples,
            rotations=True, input_actions=input_actions,
        )
        metrics = evaluate(
            projected, validation_loader, device, actions,
            progress_desc=f"projected_channel EQ seeds {seed_a}+{seed_b}",
        )
        destination.mkdir(parents=True, exist_ok=True)
        source_hash = checkpoint_sha256(source_checkpoint)
        write_json(destination / "projection.json", dict(
            pair=[seed_a, seed_b], source_checkpoint=str(source_checkpoint.resolve()),
            source_sha256=source_hash, recalibration_examples=recalibrated,
            **diagnostics,
        ))
        result = dict(family="eq", variant="projected_channel",
                      pair=[seed_a, seed_b], metrics=metrics)
        write_json(metrics_path, result)
        checkpoint = dict(
            state_dict={key: value.detach().cpu().clone()
                        for key, value in projected.state_dict().items()},
            fields=list(projected.fields), group_order=projected.group_order,
            group=group_name, tied_batch_norm=True, family="eq",
            variant="projected_channel", merged_seeds=[seed_a, seed_b],
            config=config, architecture=payload["architecture"],
            source_variant="basic_channel", source_sha256=source_hash,
            environment=environment_info(device),
        )
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        results.append(result)
        comparison.append(json.loads(source_metrics.read_text()))
        phase_metrics = source / f"pair_{seed_a}_{seed_b}" / "phase_equivariant" / "metrics.json"
        comparison.append(json.loads(phase_metrics.read_text()))
        comparison.append(result)
        print(f"projected_channel EQ {seed_a}+{seed_b}: "
              f"CE={metrics['cross_entropy']:.5f} acc={metrics['accuracy']:.2%} "
              f"inv={metrics['invariance_error']:.3e}", flush=True)

    metrics = ("cross_entropy", "accuracy", "invariance_error",
               "max_logit_rotation_error")
    rows = [row["metrics"] for row in results]
    summary = dict(
        family="eq", variant="projected_channel", pairs=len(rows),
        **{f"{metric}_{stat}": number
           for metric in metrics
           for stat, number in (
               ("mean", statistics.mean(row[metric] for row in rows)),
               ("sd", statistics.stdev(row[metric] for row in rows)
                if len(rows) > 1 else 0.0),
               ("min", min(row[metric] for row in rows)),
               ("max", max(row[metric] for row in rows)),
           )},
    )
    write_json(output / "summary.json", summary)
    write_json(output / "complete.json", dict(completed=len(results), total=len(pairs)))
    plot_projected_zipit(output, comparison, group_name)


def plot_projected_zipit(output, results, group="C4"):
    """Plot group-aware, unconstrained and post-hoc projected ZipIt."""
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = ("basic_channel", "projected_channel", "phase_equivariant")
    labels = {
        "basic_channel": "Unconstrained",
        "projected_channel": "Unconstrained\nthen projected",
        "phase_equivariant": f"{group} group-aware",
    }
    colors = {"basic_channel": "C3", "projected_channel": "C2",
              "phase_equivariant": "C0"}
    metrics = (("accuracy", "Validation accuracy"),
               ("cross_entropy", "Validation cross-entropy"),
               ("invariance_error", "Output invariance error"))
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, (metric, title) in zip(axes, metrics):
        for index, variant in enumerate(variants):
            values = [row["metrics"][metric] for row in results
                      if row["variant"] == variant]
            axis.bar(index, sum(values) / len(values), color=colors[variant], alpha=0.8)
            axis.scatter([index] * len(values), values, color="black", s=20, zorder=3)
        axis.set(title=title, xticks=range(len(variants)),
                 xticklabels=[labels[value] for value in variants])
        axis.grid(axis="y", alpha=0.2)
    axes[2].set_yscale("log")
    figure.suptitle(f"Post-hoc equivariant projection after {group} channel ZipIt")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output / "projected_zipit_comparison.png", dpi=180)
    plt.close(figure)


def plot_eq_zipit_variants(output, results, group="C4"):
    """Plot paired accuracy, loss, and invariance for the two EQ ZipIt variants."""
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = ("phase_equivariant", "basic_channel")
    labels = {"phase_equivariant": f"{group} group-aware",
              "basic_channel": "Basic channels"}
    colors = {"phase_equivariant": "C0", "basic_channel": "C3"}
    metrics = (("accuracy", "Validation accuracy"),
               ("cross_entropy", "Validation cross-entropy"),
               ("invariance_error", "Output invariance error"))
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, (metric, title) in zip(axes, metrics):
        for index, variant in enumerate(variants):
            values = [row["metrics"][metric] for row in results
                      if row["variant"] == variant]
            mean = sum(values) / len(values)
            axis.bar(index, mean, color=colors[variant], alpha=0.75,
                     label=labels[variant])
            axis.scatter([index] * len(values), values, color="black", s=20, zorder=3)
        axis.set(title=title, xticks=range(2),
                 xticklabels=[labels[value] for value in variants])
        axis.tick_params(axis="x", rotation=15)
        axis.grid(axis="y", alpha=0.2)
    axes[2].set_yscale("log")
    figure.suptitle(
        f"{group}-equivariant endpoints: group-aware versus unconstrained ZipIt")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output / "eq_zipit_variants.png", dpi=180)
    plt.close(figure)


def plot_independent_interpolations(output):
    """Plot all independent-seed pairs and their descriptive mean and range."""
    import csv
    import os
    import statistics
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = sorted(output.glob("*/pair_*/*/step_*.json"))
    if not paths:
        raise FileNotFoundError(f"No independent interpolation results in {output}")
    rows = []
    for path in paths:
        record = json.loads(path.read_text())
        row = {key: record[key] for key in
               ("family", "direction", "start_seed", "end_seed", "step", "alpha")}
        row["pair"] = "-".join(map(str, record["pair"]))
        row.update({key: record["metrics"][key] for key in
                    ("cross_entropy", "accuracy", "invariance_error")})
        rows.append(row)
    with (output / "interpolations.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = ("cross_entropy", "accuracy", "invariance_error")
    colors = {"eq": "C0", "cnn": "C1"}
    titles = {"cross_entropy": "Validation cross-entropy",
              "accuracy": "Validation accuracy",
              "invariance_error": "Output invariance error"}
    summaries = []
    for family in sorted({row["family"] for row in rows}):
        for direction in ("a_to_b", "b_to_a"):
            for alpha in sorted({row["alpha"] for row in rows}):
                values = [row for row in rows if row["family"] == family
                          and row["direction"] == direction and row["alpha"] == alpha]
                summaries.append(dict(
                    family=family, direction=direction, alpha=alpha, pairs=len(values),
                    **{f"{metric}_{stat}": number
                       for metric in metrics
                       for stat, number in (
                           ("mean", statistics.mean(row[metric] for row in values)),
                           ("sd", statistics.stdev(row[metric] for row in values)
                            if len(values) > 1 else 0.0),
                           ("min", min(row[metric] for row in values)),
                           ("max", max(row[metric] for row in values)),
                       )},
                ))
    write_json(output / "grouped_summary.json", summaries)

    for direction in ("a_to_b", "b_to_a"):
        figure, axes = plt.subplots(1, 3, figsize=(14, 4))
        for axis, metric in zip(axes, metrics):
            for family in ("eq", "cnn"):
                family_rows = [row for row in rows if row["family"] == family
                               and row["direction"] == direction]
                for pair in sorted({row["pair"] for row in family_rows}):
                    pair_rows = sorted((row for row in family_rows if row["pair"] == pair),
                                       key=lambda row: row["alpha"])
                    axis.plot([row["alpha"] for row in pair_rows],
                              [row[metric] for row in pair_rows], color=colors[family],
                              alpha=0.3, linewidth=1)
                summary = [row for row in summaries if row["family"] == family
                           and row["direction"] == direction]
                axis.plot([row["alpha"] for row in summary],
                          [row[f"{metric}_mean"] for row in summary],
                          color=colors[family], marker="o", linewidth=2, label=family.upper())
                axis.fill_between([row["alpha"] for row in summary],
                                  [row[f"{metric}_min"] for row in summary],
                                  [row[f"{metric}_max"] for row in summary],
                                  color=colors[family], alpha=0.12)
            axis.set(title=titles[metric], xlabel=f"Alpha ({direction.replace('_', ' ')})")
            axis.grid(alpha=0.2)
        axes[2].set_yscale("log")
        axes[0].legend()
        figure.suptitle(
            f"Independent-initialization interpolation {direction.replace('_', ' ')}; "
            "three seed pairs (thin), mean and range"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(output / f"independent_interpolations_{direction}.png", dpi=180)
        plt.close(figure)

    symmetry = [json.loads(path.read_text()) for path in output.glob("*/pair_*/symmetry.json")]
    write_json(output / "symmetry_summary.json", dict(
        pairs=len(symmetry),
        max_state_abs_difference=max(item["max_state_abs_difference"] for item in symmetry),
        max_metric_abs_difference={metric: max(
            item["max_metric_abs_difference"][metric] for item in symmetry)
            for metric in metrics},
    ))


def plot_interpolations(output):
    """Write tidy results and curves after averaging pairs within each seed."""
    import csv
    import os
    import statistics
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = sorted(output.glob("seed_*/*/pair_*/*/step_*.json"))
    if not paths:
        raise FileNotFoundError(f"No interpolation results in {output}")
    rows = []
    for path in paths:
        record = json.loads(path.read_text())
        row = {key: record[key] for key in
               ("family", "base_seed", "direction", "start_branch", "end_branch", "step", "alpha")}
        row["pair"] = "-".join(map(str, record["pair"]))
        row["canonical_alpha"] = (record["alpha"] if record["direction"] == "a_to_b"
                                  else 1.0 - record["alpha"])
        row.update({key: record["metrics"][key] for key in
                    ("cross_entropy", "accuracy", "invariance_error")})
        rows.append(row)
    with (output / "interpolations.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = ("cross_entropy", "accuracy", "invariance_error")
    families = sorted({row["family"] for row in rows})
    directions = ("a_to_b", "b_to_a")
    seed_curves = []
    for family in families:
        for direction in directions:
            family_seeds = sorted({row["base_seed"] for row in rows if row["family"] == family})
            for seed in family_seeds:
                seed_rows = [row for row in rows if row["family"] == family
                             and row["direction"] == direction and row["base_seed"] == seed]
                for alpha in sorted({row["canonical_alpha"] for row in seed_rows}):
                    selected = [row for row in seed_rows
                                if abs(row["canonical_alpha"] - alpha) < 1e-12]
                    seed_curves.append(dict(
                        family=family, direction=direction, base_seed=seed, alpha=alpha,
                        **{metric: statistics.mean(row[metric] for row in selected)
                           for metric in metrics},
                    ))
    grouped = []
    for family in families:
        for direction in directions:
            selected = [row for row in seed_curves if row["family"] == family
                        and row["direction"] == direction]
            for alpha in sorted({row["alpha"] for row in selected}):
                at_alpha = [row for row in selected if abs(row["alpha"] - alpha) < 1e-12]
                grouped.append(dict(
                    family=family, direction=direction, alpha=alpha, seeds=len(at_alpha),
                    **{f"{metric}_{stat}": value
                       for metric in metrics
                       for stat, value in (
                           ("mean", statistics.mean(row[metric] for row in at_alpha)),
                           ("sd", statistics.stdev(row[metric] for row in at_alpha)
                            if len(at_alpha) > 1 else 0.0),
                       )},
                ))
    write_json(output / "grouped_summary.json", grouped)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = {"eq": "C0", "cnn": "C1"}
    titles = {"cross_entropy": "Validation cross-entropy",
              "accuracy": "Validation accuracy",
              "invariance_error": "Output invariance error"}
    for axis, metric in zip(axes, metrics):
        for family in families:
            for direction, linestyle in zip(directions, ("-", "--")):
                selected = [row for row in grouped if row["family"] == family
                            and row["direction"] == direction]
                axis.plot([row["alpha"] for row in selected],
                          [row[f"{metric}_mean"] for row in selected],
                          color=colors[family], linestyle=linestyle,
                          marker="o" if direction == "a_to_b" else None,
                          label=f"{family.upper()} {direction.replace('_', ' ')}")
                if direction == "a_to_b":
                    axis.fill_between(
                        [row["alpha"] for row in selected],
                        [row[f"{metric}_mean"] - row[f"{metric}_sd"] for row in selected],
                        [row[f"{metric}_mean"] + row[f"{metric}_sd"] for row in selected],
                        color=colors[family], alpha=0.15,
                    )
        axis.set(title=titles[metric], xlabel="Canonical alpha (branch A to B)")
        axis.grid(alpha=0.2)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    figure.suptitle("Bidirectional branch interpolation; pair mean within seed, mean ± SD over seeds")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output / "grouped_interpolations.png", dpi=180)
    plt.close(figure)

    for direction in directions:
        figure, axes = plt.subplots(1, 3, figsize=(14, 4))
        for axis, metric in zip(axes, metrics):
            for family in families:
                selected = [row for row in grouped if row["family"] == family
                            and row["direction"] == direction]
                directional = sorted(
                    ((row["alpha"] if direction == "a_to_b" else 1.0 - row["alpha"], row)
                     for row in selected),
                    key=lambda item: item[0],
                )
                alphas = [item[0] for item in directional]
                means = [item[1][f"{metric}_mean"] for item in directional]
                deviations = [item[1][f"{metric}_sd"] for item in directional]
                axis.plot(alphas, means, color=colors[family], marker="o",
                          label=family.upper())
                axis.fill_between(alphas,
                                  [mean - sd for mean, sd in zip(means, deviations)],
                                  [mean + sd for mean, sd in zip(means, deviations)],
                                  color=colors[family], alpha=0.15)
            axis.set(title=titles[metric], xlabel=f"Alpha ({direction.replace('_', ' ')})")
            axis.grid(alpha=0.2)
        axes[2].set_yscale("log")
        axes[0].legend()
        figure.suptitle(
            f"Branch interpolation {direction.replace('_', ' ')}; "
            "pair mean within seed, mean ± SD over seeds"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(output / f"grouped_interpolations_{direction}.png", dpi=180)
        plt.close(figure)

    symmetry = [json.loads(path.read_text())
                for path in output.glob("seed_*/*/pair_*/symmetry.json")]
    write_json(output / "symmetry_summary.json", dict(
        pairs=len(symmetry),
        max_state_abs_difference=max(item["max_state_abs_difference"] for item in symmetry),
        max_metric_abs_difference={metric: max(
            item["max_metric_abs_difference"][metric] for item in symmetry)
            for metric in metrics},
    ))


def evaluate_checkpoint(checkpoint, root, device, split="validation", download=False):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    validate_config(config)
    torch.set_num_threads(config["threads"])
    seed_everything(payload["seed"])
    model, architecture = build_configured_model(payload["family"], config)
    if architecture != payload["architecture"]:
        raise ValueError("Reconstructed architecture differs from checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32)
    if split == "validation":
        _, dataset, _ = training_data(root, config, download)
    else:
        dataset = test_data(root, download, dataset=config.get("dataset", "mnist"))
    result = evaluate(
        model, make_loader(dataset, config, device, config["split_seed"]), device,
        symmetry_actions(symmetry_group(config)))
    path = checkpoint.with_name(f"{checkpoint.stem}_{split}_evaluation.json")
    write_json(path, dict(checkpoint=str(checkpoint.resolve()), split=split,
                          environment=environment_info(device), **result))
    print(json.dumps(result, indent=2))
    print(f"Saved {path}")


@torch.inference_mode()
def print_predictions(checkpoint, root, device, split="validation", count=20,
                      sample_seed=0, download=False):
    if count < 1:
        raise ValueError("count must be positive")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    validate_config(config)
    torch.set_num_threads(config["threads"])
    seed_everything(payload["seed"])
    model, architecture = build_configured_model(payload["family"], config)
    if architecture != payload["architecture"]:
        raise ValueError("Reconstructed architecture differs from checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    if split == "validation":
        _, dataset, _ = training_data(root, config, download)
    else:
        dataset = test_data(root, download, dataset=config.get("dataset", "mnist"))
    if count > len(dataset):
        raise ValueError(f"Requested {count} predictions from a {len(dataset)}-image split")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(sample_seed))[:count]
    actions = symmetry_actions(symmetry_group(config))
    print(f"checkpoint={checkpoint} family={payload['family']} split={split} device={device}")
    print("index  true  " + "  ".join(f"pred@{label}" for label, _ in actions)
          + "  conf@identity")
    for index in indices.tolist():
        image, label = dataset[index]
        batch = image.unsqueeze(0).to(device)
        probabilities = [model(action(batch)).softmax(-1)[0] for _, action in actions]
        predictions = [probability.argmax().item() for probability in probabilities]
        confidence = probabilities[0][predictions[0]].item()
        print(f"{index:5d}  {label:4d}  " + "  ".join(f"{value:7d}" for value in predictions)
              + f"  {confidence:6.2%}")


@torch.inference_mode()
def save_prediction_grid(checkpoint, root, device, split="validation", rotation=0,
                         sample_seed=0, output=None, download=False):
    """Save 100 sampled images with true/predicted labels and confidence."""
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    validate_config(config)
    torch.set_num_threads(config["threads"])
    seed_everything(payload["seed"])
    model, architecture = build_configured_model(payload["family"], config)
    if architecture != payload["architecture"]:
        raise ValueError("Reconstructed architecture differs from checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    if split == "validation":
        _, dataset, _ = training_data(root, config, download)
    else:
        dataset = test_data(root, download, dataset=config.get("dataset", "mnist"))
    if len(dataset) < 100:
        raise ValueError(f"Need 100 images for a 10x10 grid; {split} has {len(dataset)}")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(sample_seed))[:100]
    images = torch.stack([dataset[index][0] for index in indices.tolist()])
    labels = torch.tensor([dataset[index][1] for index in indices.tolist()])
    turns = rotation // 90
    displayed = torch.rot90(images, turns, (-2, -1))
    probabilities = model(displayed.to(device)).softmax(-1).cpu()
    predictions = probabilities.argmax(-1)
    confidence = probabilities.gather(1, predictions[:, None]).squeeze(1)

    figure, axes = plt.subplots(10, 10, figsize=(12, 13))
    for position, axis in enumerate(axes.flat):
        correct = predictions[position].item() == labels[position].item()
        axis.imshow(displayed[position, 0], cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(
            f"y={labels[position].item()}  p={predictions[position].item()}\n"
            f"{confidence[position].item():.0%}",
            fontsize=7,
            color="black" if correct else "red",
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("0.8" if correct else "red")
            spine.set_linewidth(0.5 if correct else 1.5)
    accuracy = (predictions == labels).float().mean().item()
    figure.suptitle(
        f"{payload['family'].upper()} — {split} sample — rotation {rotation}° — "
        f"{int((predictions == labels).sum())}/100 correct",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.975), pad=0.5)
    if output is None:
        output = checkpoint.with_name(f"{checkpoint.stem}_{split}_predictions_r{rotation}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(f"Saved {output} ({accuracy:.1%} correct in displayed sample)")


def plot(output):
    import csv
    import os
    import statistics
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

    families = sorted({path.parent.name for path in runs})
    grouped_rows = []
    histories = {
        family: [json.loads(path.read_text()) for path in runs if path.parent.name == family]
        for family in families
    }
    metrics = ("cross_entropy", "accuracy", "invariance_error")
    for family, family_histories in histories.items():
        epoch_count = min(len(history) for history in family_histories)
        for epoch in range(1, epoch_count + 1):
            row = {"family": family, "epoch": epoch, "seeds": len(family_histories)}
            for metric in metrics:
                values = [history[epoch - 1]["validation"][metric] for history in family_histories]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
            grouped_rows.append(row)
    with (output / "grouped_by_epoch.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grouped_rows[0]))
        writer.writeheader()
        writer.writerows(grouped_rows)

    best_grouped = []
    for family in families:
        selected = [json.loads(path.read_text()) for path in
                    sorted(output.glob(f"seed_*/{family}/best_validation.json"))]
        final = [history[-1]["validation"] for history in histories[family]]
        result = {"family": family, "seeds": len(selected)}
        for prefix, records in (("selected", selected), ("final", final)):
            for metric in metrics:
                values = [record[metric] for record in records]
                result[f"{prefix}_{metric}_mean"] = statistics.mean(values)
                result[f"{prefix}_{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        recalls = []
        for digit in range(10):
            values = [record["per_class_recall"][digit] for record in selected]
            recalls.append({"digit": digit, "mean": statistics.mean(values),
                            "sd": statistics.stdev(values) if len(values) > 1 else 0.0})
        result["selected_per_class_recall"] = recalls
        best_grouped.append(result)
    write_json(output / "grouped_summary.json", best_grouped)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = {"eq": "C0", "cnn": "C1"}
    titles = {"cross_entropy": "Validation cross-entropy",
              "accuracy": "Validation accuracy",
              "invariance_error": "Output invariance error"}
    for axis, metric in zip(axes, metrics):
        for family in families:
            rows_for_family = [row for row in grouped_rows if row["family"] == family]
            epochs = [row["epoch"] for row in rows_for_family]
            means = [row[f"{metric}_mean"] for row in rows_for_family]
            deviations = [row[f"{metric}_sd"] for row in rows_for_family]
            axis.plot(epochs, means, marker="o", color=colors.get(family), label=family.upper())
            axis.fill_between(epochs, [m - s for m, s in zip(means, deviations)],
                              [m + s for m, s in zip(means, deviations)],
                              color=colors.get(family), alpha=0.18)
        axis.set(title=titles[metric], xlabel="Epoch")
        axis.set_xticks(sorted({row["epoch"] for row in grouped_rows}))
        axis.grid(alpha=0.2)
    axes[1].set_ylim(0.9, 1.0)
    axes[2].set_yscale("log")
    axes[0].legend()
    figure.suptitle("Mean ± SD across independent seeds")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(output / "grouped_training.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4.5))
    positions = torch.arange(10, dtype=torch.float64).numpy()
    width = 0.36
    for offset, result in zip((-width / 2, width / 2), best_grouped):
        recall = result["selected_per_class_recall"]
        axis.bar(positions + offset, [item["mean"] for item in recall], width,
                 yerr=[item["sd"] for item in recall], capsize=2,
                 label=result["family"].upper(), color=colors.get(result["family"]))
    axis.set(title="Per-class recall at validation-selected epoch",
             xlabel="Digit", ylabel="Recall", xticks=positions)
    axis.set_ylim(0.8, 1.01)
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "grouped_per_class_recall.png", dpi=180)
    plt.close(figure)

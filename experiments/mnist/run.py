"""Training validation for the planar MNIST experiment."""
import json
import hashlib
import itertools
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from common.engine import evaluate, train_epoch
from common.runtime import (environment_info, move_tensors, save_checkpoint,
                            seed_everything, seed_worker, write_json)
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
            initial = evaluate(model, val_loader, device, rotation_actions(),
                               progress_desc=f"{family} s{seed} initial validation")
            write_json(destination / "initial_validation.json", initial)
            history, best = [], float("inf")
            for epoch in range(1, config["epochs"] + 1):
                start = time.monotonic()
                label = f"{family} s{seed} epoch {epoch}/{config['epochs']}"
                training_metrics = train_epoch(model, loader, optimizer, device, augment_c4,
                                               augmentation_rng, progress_desc=f"{label} train")
                validation_metrics = evaluate(model, val_loader, device, rotation_actions(),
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
    plot(output)


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_branches(source, output, root, device, seeds, families,
                   branches=4, epochs=2, checkpoint_name="last.pt", download=False):
    """Fine-tune fixed-epoch branches from completed common checkpoints."""
    if branches < 2 or epochs < 1:
        raise ValueError("branches must be at least 2 and epochs must be positive")
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Need distinct base seeds")
    if set(families) - {"eq", "cnn"} or len(set(families)) != len(families):
        raise ValueError("families must contain distinct eq and/or cnn entries")
    source_split = json.loads((source / "split_indices.json").read_text())
    run_protocol = dict(
        kind="same-base branches", source=str(source.resolve()), checkpoint=checkpoint_name,
        seeds=seeds, families=families, branches=branches, branch_epochs=epochs,
        optimizer="fresh Adam per branch", epoch_rng="deterministic independent shuffle and C4 streams",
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
                model, architecture = build_model(family, config["width_scale"])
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
                        model, loader, optimizer, device, augment_c4, augmentation_rng,
                        progress_desc=f"{label} train",
                    )
                    validation_metrics = evaluate(
                        model, val_loader, device, rotation_actions(),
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
    protocol = dict(
        kind="bidirectional linear interpolation of same-base branches",
        source=str(source.resolve()), seeds=seeds, families=families,
        branches=branches, pairs=[list(pair) for pair in pairs], alphas=alphas,
        checkpoint="last.pt", split="validation", rotations=[0, 90, 180, 270],
        state="all floating parameters and buffers; equal non-floating buffers copied",
        symmetry="A->B(alpha) compared with B->A(1-alpha)",
    )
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
            if any(item[0]["config"] != config or
                   item[0]["architecture"] != metadata[0][0]["architecture"]
                   for item in metadata[1:]):
                raise ValueError("Branch configs or architectures differ")
            torch.set_num_threads(config["threads"])
            _, validation, _ = training_data(root, config, download)
            loader = make_loader(validation, config, device, config["split_seed"])
            model, architecture = build_model(family, config["width_scale"])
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
                        metrics = evaluate(model, loader, device, rotation_actions(),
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
    protocol = dict(
        kind="bidirectional interpolation across independent initializations",
        source=str(source.resolve()), endpoint=f"branch_{branch}/last.pt",
        seeds=seeds, families=families, pairs=[list(pair) for pair in pairs],
        alphas=alphas, split="validation", rotations=[0, 90, 180, 270],
        state="all floating parameters and buffers; equal non-floating buffers copied",
        symmetry="seed A->B(alpha) compared with seed B->A(1-alpha)",
    )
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
        model, architecture = build_model(family, config["width_scale"])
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
                    metrics = evaluate(model, loader, device, rotation_actions(), progress_desc=label)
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
def verify_aligned_endpoint(original_state, aligned_state, model_factory, loader, device):
    """Check that a parameter permutation preserves logits and output invariance."""
    original = model_factory().to(device=device, dtype=torch.float32).eval()
    aligned = model_factory().to(device=device, dtype=torch.float32).eval()
    original.load_state_dict(original_state, strict=True)
    aligned.load_state_dict(aligned_state, strict=True)
    max_logit_difference = 0.0
    max_probability_difference = 0.0
    invariance = [0.0, 0.0]
    count = 0
    for images, _ in loader:
        images = images.to(device)
        references = [None, None]
        for _, action in rotation_actions():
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
    invariance = [value / (count * len(rotation_actions())) for value in invariance]
    result = dict(
        examples=count,
        rotations=[0, 90, 180, 270],
        max_logit_abs_difference=max_logit_difference,
        max_probability_abs_difference=max_probability_difference,
        original_invariance_error=invariance[0],
        aligned_invariance_error=invariance[1],
        invariance_error_abs_difference=abs(invariance[0] - invariance[1]),
    )
    if max_logit_difference > 5e-4 or max_probability_difference > 5e-5:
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
    protocol = dict(
        kind="weight-matched bidirectional interpolation across independent initializations",
        alignment="coordinate-ascent Hungarian weight matching",
        eq_permutation_unit="complete regular-representation field",
        source=str(source.resolve()), raw_output=str(raw_output.resolve()),
        endpoint=f"branch_{branch}/last.pt", seeds=seeds, families=families,
        pairs=[list(pair) for pair in pairs], alphas=alphas, split="validation",
        rotations=[0, 90, 180, 270],
    )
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
            model, architecture = build_model(family, config["width_scale"])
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
                    endpoints[seed_b], aligned_b, model_factory, loader, device)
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
                    metrics = evaluate(model, loader, device, rotation_actions(), progress_desc=label)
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
    model, architecture = build_model(payload["family"], config["width_scale"])
    if architecture != payload["architecture"]:
        raise ValueError("Reconstructed architecture differs from checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    if split == "validation":
        _, dataset, _ = training_data(root, config, download)
    else:
        dataset = test_data(root, download)
    if count > len(dataset):
        raise ValueError(f"Requested {count} predictions from a {len(dataset)}-image split")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(sample_seed))[:count]
    print(f"checkpoint={checkpoint} family={payload['family']} split={split} device={device}")
    print("index  true  pred@0  pred@90  pred@180  pred@270  conf@0")
    for index in indices.tolist():
        image, label = dataset[index]
        batch = image.unsqueeze(0).to(device)
        probabilities = [model(action(batch)).softmax(-1)[0] for _, action in rotation_actions()]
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
    model, architecture = build_model(payload["family"], config["width_scale"])
    if architecture != payload["architecture"]:
        raise ValueError("Reconstructed architecture differs from checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    if split == "validation":
        _, dataset, _ = training_data(root, config, download)
    else:
        dataset = test_data(root, download)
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

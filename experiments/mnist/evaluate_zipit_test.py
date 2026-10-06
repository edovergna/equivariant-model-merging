"""One-time held-out test evaluation for the locked C4 ZipIt protocol."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from common.engine import evaluate
from common.runtime import environment_info, write_json
from experiments.mnist.data import test_data
from experiments.mnist.models import KERNELS, PADDINGS, build_model
from experiments.mnist.run import checkpoint_sha256, make_loader, rotation_actions, validate_config
from experiments.mnist.zipit_eq import ExpandedEquivariantCNN


ROOT = Path(__file__).resolve().parents[2]


def load_model(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    validate_config(config)
    if "fields" in payload:
        model = ExpandedEquivariantCNN(
            payload["fields"], KERNELS, PADDINGS,
            tied_batch_norm=payload["tied_batch_norm"],
            group_order=payload.get("group_order", 4),
        )
        # These fixed spatial buffers are materialized when ESCNN is expanded;
        # their shapes are checkpoint data rather than constructor parameters.
        for name in ("mask", "pool1_filter", "pool2_filter", "pool3_filter"):
            setattr(model, name, payload["state_dict"][name].clone())
    else:
        model, architecture = build_model(
            payload["family"], config["width_scale"], config.get("group", "C4"))
        if architecture != payload["architecture"]:
            raise ValueError(f"Architecture mismatch in {checkpoint}")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device=device, dtype=torch.float32).eval(), config


def checkpoint_table(locked: dict, standard: Path, variants: Path):
    rows = []
    for seed_a, seed_b in locked["pairs"]:
        pair = f"pair_{seed_a}_{seed_b}"
        rows.extend([
            ("cnn", pair, standard / "cnn" / pair / "merged.pt"),
            ("field_no_phase", pair, standard / "eq" / pair / "merged.pt"),
            ("basic_channel", pair, variants / pair / "basic_channel" / "merged.pt"),
            ("phase_equivariant", pair,
             variants / pair / "phase_equivariant" / "merged.pt"),
        ])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path,
                        default=ROOT / "configs/mnist/zipit_c4_locked.json")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/mnist/zipit_c4_locked_test")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")

    locked = json.loads(args.protocol.read_text())
    standard = ROOT / locked["validation_outputs"]["standard"]
    variants = ROOT / locked["validation_outputs"]["equivariant_variants"]
    checkpoints = checkpoint_table(locked, standard, variants)
    missing = [str(path) for _, _, path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing locked merged checkpoints: {missing}")

    manifest = dict(
        protocol=locked,
        protocol_file=str(args.protocol.resolve()),
        split="test",
        checkpoints={f"{method}/{pair}": {
            "path": str(path.resolve()), "sha256": checkpoint_sha256(path)
        } for method, pair, path in checkpoints},
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = args.output_dir / "protocol.lock.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("The locked test manifest differs from the existing evaluation")
    write_json(manifest_file, manifest)

    all_results = []
    dataset = None
    reference_config = None
    for method, pair, checkpoint in checkpoints:
        result_file = args.output_dir / method / f"{pair}.json"
        if result_file.exists():
            all_results.append(json.loads(result_file.read_text()))
            continue
        model, config = load_model(checkpoint, device)
        comparable = {key: value for key, value in config.items()
                      if key not in ("models", "seeds")}
        if reference_config is None:
            reference_config = comparable
            torch.set_num_threads(config["threads"])
            dataset = test_data(args.data_root, args.download)
        elif comparable != reference_config:
            raise ValueError("Merged checkpoints use different training protocols")
        loader = make_loader(dataset, config, device, config["split_seed"])
        metrics = evaluate(
            model, loader, device, rotation_actions(),
            progress_desc=f"test {method} {pair}",
        )
        result = dict(method=method, pair=[int(value) for value in pair[5:].split("_")],
                      checkpoint=str(checkpoint.resolve()), metrics=metrics)
        result_file.parent.mkdir(parents=True, exist_ok=True)
        write_json(result_file, result)
        all_results.append(result)
        print(f"{method} {pair}: acc={metrics['accuracy']:.2%} "
              f"CE={metrics['cross_entropy']:.5f} inv={metrics['invariance_error']:.3e}",
              flush=True)

    metrics = ("accuracy", "cross_entropy", "invariance_error",
               "max_logit_rotation_error")
    summary = []
    for method in locked["methods"]:
        rows = [row["metrics"] for row in all_results if row["method"] == method]
        summary.append(dict(
            method=method, pairs=len(rows),
            **{f"{metric}_{stat}": value for metric in metrics for stat, value in (
                ("mean", statistics.mean(row[metric] for row in rows)),
                ("sd", statistics.stdev(row[metric] for row in rows)),
                ("min", min(row[metric] for row in rows)),
                ("max", max(row[metric] for row in rows)),
            )},
        ))
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "complete.json", dict(
        evaluated=len(all_results), expected=len(checkpoints),
        split="test", environment=environment_info(device),
    ))


if __name__ == "__main__":
    main()

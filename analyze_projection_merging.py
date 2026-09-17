import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from interpolate import interpolate_state_dict, resolve_device
from main import build_model, make_loaders
from models import project_shared_state_dict
from train import evaluate
from utils import equivariance_error


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare projection and merging in a shared ambient architecture."
    )
    parser.add_argument("--checkpoints_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--hidden_dim", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=tuple(range(10)))
    parser.add_argument("--num_alphas", type=int, default=21)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def load_states(checkpoints_dir, architecture, seeds):
    paths = {
        seed: checkpoints_dir / architecture / f"seed_{seed}" / "model.pth"
        for seed in seeds
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing checkpoints:\n" + "\n".join(f"  {path}" for path in missing)
        )
    return {
        seed: torch.load(path, map_location="cpu", weights_only=True)
        for seed, path in paths.items()
    }


def max_state_difference(state_a, state_b):
    return max(
        float(torch.max(torch.abs(state_a[name] - state_b[name])))
        for name in state_a
    )


def evaluate_path(
    model,
    loader,
    criterion,
    device,
    alphas,
    state_a,
    state_b,
    path_type,
    method,
    seed_a,
    seed_b,
    hidden_dim,
):
    projected_a = project_shared_state_dict(state_a)
    projected_b = project_shared_state_dict(state_b)
    rows = []
    maximum_commutation_error = 0.0

    for alpha in alphas:
        alpha = float(alpha)
        ambient_state = interpolate_state_dict(state_a, state_b, alpha)
        if method == "ambient":
            evaluated_state = ambient_state
        elif method == "project_after_merge":
            evaluated_state = project_shared_state_dict(ambient_state)
            projected_then_merged = interpolate_state_dict(
                projected_a,
                projected_b,
                alpha,
            )
            maximum_commutation_error = max(
                maximum_commutation_error,
                max_state_difference(evaluated_state, projected_then_merged),
            )
        elif method == "merge_after_projection":
            evaluated_state = interpolate_state_dict(
                projected_a,
                projected_b,
                alpha,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        model.load_state_dict(evaluated_state)
        rows.append(
            {
                "hidden_dim": hidden_dim,
                "ambient_parameters": 16 * hidden_dim,
                "path_type": path_type,
                "method": method,
                "seed_a": seed_a,
                "seed_b": seed_b,
                "alpha": alpha,
                "test_mse": evaluate(model, loader, criterion, device),
                "equivariance_error": equivariance_error(model, loader, device),
            }
        )

    return rows, maximum_commutation_error


def save_csv(rows, path):
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summaries = []
    groups = sorted(
        {(row["path_type"], row["method"], row["alpha"]) for row in rows}
    )
    for path_type, method, alpha in groups:
        selected = [
            row
            for row in rows
            if row["path_type"] == path_type
            and row["method"] == method
            and row["alpha"] == alpha
        ]
        for metric in ("test_mse", "equivariance_error"):
            values = np.array([row[metric] for row in selected])
            summaries.append(
                {
                    "hidden_dim": selected[0]["hidden_dim"],
                    "ambient_parameters": selected[0]["ambient_parameters"],
                    "path_type": path_type,
                    "method": method,
                    "alpha": alpha,
                    "metric": metric,
                    "num_paths": len(values),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                }
            )
    return summaries


def plot_results(rows, output_path):
    path_types = ("equivariant_equivariant", "augmented_augmented", "equivariant_augmented")
    titles = {
        "equivariant_equivariant": "Hard ↔ hard",
        "augmented_augmented": "Augmented ↔ augmented",
        "equivariant_augmented": "Hard ↔ augmented",
    }
    metrics = (("test_mse", "Test MSE"), ("equivariance_error", "Equivariance error"))
    styles = {
        "ambient": ("tab:red", "-"),
        "project_after_merge": ("tab:blue", "--"),
        "merge_after_projection": ("tab:green", ":"),
    }
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)

    for column, path_type in enumerate(path_types):
        path_rows = [row for row in rows if row["path_type"] == path_type]
        methods = list(dict.fromkeys(row["method"] for row in path_rows))
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            for method in methods:
                method_rows = [row for row in path_rows if row["method"] == method]
                pairs = sorted({(row["seed_a"], row["seed_b"]) for row in method_rows})
                color, line_style = styles[method]
                for seed_a, seed_b in pairs:
                    pair_rows = [
                        row
                        for row in method_rows
                        if row["seed_a"] == seed_a and row["seed_b"] == seed_b
                    ]
                    pair_rows.sort(key=lambda row: row["alpha"])
                    axis.plot(
                        [row["alpha"] for row in pair_rows],
                        [max(row[metric], 1e-16) for row in pair_rows],
                        color=color,
                        linestyle=line_style,
                        linewidth=0.7,
                        alpha=min(0.12, 2.0 / len(pairs)),
                    )
                alphas = sorted({row["alpha"] for row in method_rows})
                means = [
                    np.mean(
                        [row[metric] for row in method_rows if row["alpha"] == alpha]
                    )
                    for alpha in alphas
                ]
                axis.plot(
                    alphas,
                    np.maximum(means, 1e-16),
                    color=color,
                    linestyle=line_style,
                    linewidth=2.5,
                    label=method.replace("_", " "),
                )

            if row_index == 0:
                axis.set_title(titles[path_type])
            axis.set_xlabel("Interpolation coefficient α")
            axis.set_ylabel(ylabel)
            axis.set_yscale("log")
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)

    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    if args.hidden_dim % 8:
        raise ValueError("--hidden_dim must be a multiple of 8")
    if len(args.seeds) < 2:
        raise ValueError("At least two seeds are required")
    if args.num_alphas < 2:
        raise ValueError("--num_alphas must be at least two")

    device = resolve_device(args.device)
    _, _, test_loader = make_loaders(args.data_seed, args.batch_size)
    criterion = nn.MSELoss()
    model = build_model("shared_augmented", args.hidden_dim).to(device)
    alphas = np.linspace(0.0, 1.0, args.num_alphas)
    equivariant_states = load_states(
        args.checkpoints_dir,
        "shared_equivariant",
        args.seeds,
    )
    augmented_states = load_states(
        args.checkpoints_dir,
        "shared_augmented",
        args.seeds,
    )
    rows = []
    commutation_rows = []

    experiments = []
    experiments.extend(
        (
            "equivariant_equivariant",
            "ambient",
            seed_a,
            seed_b,
            equivariant_states[seed_a],
            equivariant_states[seed_b],
        )
        for seed_a, seed_b in combinations(args.seeds, 2)
    )
    for seed_a, seed_b in combinations(args.seeds, 2):
        for method in ("ambient", "project_after_merge", "merge_after_projection"):
            experiments.append(
                (
                    "augmented_augmented",
                    method,
                    seed_a,
                    seed_b,
                    augmented_states[seed_a],
                    augmented_states[seed_b],
                )
            )
    for seed_a, seed_b in product(args.seeds, repeat=2):
        for method in ("ambient", "project_after_merge", "merge_after_projection"):
            experiments.append(
                (
                    "equivariant_augmented",
                    method,
                    seed_a,
                    seed_b,
                    equivariant_states[seed_a],
                    augmented_states[seed_b],
                )
            )

    for path_type, method, seed_a, seed_b, state_a, state_b in experiments:
        path_rows, commutation_error = evaluate_path(
            model,
            test_loader,
            criterion,
            device,
            alphas,
            state_a,
            state_b,
            path_type,
            method,
            seed_a,
            seed_b,
            args.hidden_dim,
        )
        rows.extend(path_rows)
        if method == "project_after_merge":
            commutation_rows.append(
                {
                    "hidden_dim": args.hidden_dim,
                    "path_type": path_type,
                    "seed_a": seed_a,
                    "seed_b": seed_b,
                    "maximum_parameter_difference": commutation_error,
                }
            )
        print(f"Completed {path_type} {method} pair ({seed_a}, {seed_b})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = summarize(rows)
    save_csv(rows, args.output_dir / "projection_merging_results.csv")
    save_csv(summary_rows, args.output_dir / "projection_merging_summary.csv")
    save_csv(commutation_rows, args.output_dir / "projection_commutation_check.csv")
    plot_results(rows, args.output_dir / "projection_merging_plot.png")
    maximum_error = max(
        row["maximum_parameter_difference"] for row in commutation_rows
    )
    print(f"Maximum projection/merge commutation error: {maximum_error:.6g}")
    print(f"Saved projection-merging analysis to {args.output_dir}")


if __name__ == "__main__":
    main()

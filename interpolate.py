import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from main import build_model, make_loaders
from train import evaluate
from utils import equivariance_error, select_device


def parse_args():
    parser = argparse.ArgumentParser(
        description="Linearly interpolate every within-architecture checkpoint pair."
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=Path,
        default=Path("results/first_experiment/checkpoints"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/first_experiment"),
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=("equivariant", "non_equivariant"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2, 3, 4))
    parser.add_argument("--num_alphas", type=int, default=21)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def resolve_device(requested_device: str):
    if requested_device != "auto":
        return select_device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def interpolate_state_dict(state_a, state_b, alpha):
    return {
        name: (1.0 - alpha) * state_a[name] + alpha * state_b[name]
        for name in state_a
    }


def evaluate_interpolations(args, device):
    _, _, test_loader = make_loaders(
        data_seed=args.data_seed,
        batch_size=args.batch_size,
    )
    criterion = nn.MSELoss()
    alphas = np.linspace(0.0, 1.0, args.num_alphas)
    rows = []

    for architecture in args.architectures:
        checkpoints = {
            seed: args.checkpoints_dir / architecture / f"seed_{seed}" / "model.pth"
            for seed in args.seeds
        }
        missing = [str(path) for path in checkpoints.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing checkpoints:\n" + "\n".join(f"  {path}" for path in missing)
            )

        states = {
            seed: torch.load(path, map_location="cpu", weights_only=True)
            for seed, path in checkpoints.items()
        }

        for seed_a, seed_b in combinations(args.seeds, 2):
            model = build_model(architecture).to(device)
            for alpha in alphas:
                interpolated_state = interpolate_state_dict(
                    states[seed_a],
                    states[seed_b],
                    float(alpha),
                )
                model.load_state_dict(interpolated_state)
                test_mse = evaluate(model, test_loader, criterion, device)
                equiv_error = equivariance_error(model, test_loader, device)
                rows.append(
                    {
                        "architecture": architecture,
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "alpha": float(alpha),
                        "test_mse": test_mse,
                        "equivariance_error": equiv_error,
                    }
                )
                print(
                    f"{architecture} ({seed_a}, {seed_b}) alpha={alpha:.2f} "
                    f"test_mse={test_mse:.6g} equivariance_error={equiv_error:.6g}"
                )

    return rows


def save_csv(rows, output_path):
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows, output_path):
    metrics = (
        ("test_mse", "Test MSE"),
        ("equivariance_error", "Normalized equivariance error"),
    )
    colors = {"equivariant": "tab:blue", "non_equivariant": "tab:orange"}
    architectures = list(dict.fromkeys(row["architecture"] for row in rows))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    for axis, (metric, title) in zip(axes, metrics):
        for architecture in architectures:
            architecture_rows = [
                row for row in rows if row["architecture"] == architecture
            ]
            pairs = sorted(
                {(row["seed_a"], row["seed_b"]) for row in architecture_rows}
            )
            color = colors.get(architecture)

            for seed_a, seed_b in pairs:
                pair_rows = [
                    row
                    for row in architecture_rows
                    if row["seed_a"] == seed_a and row["seed_b"] == seed_b
                ]
                pair_rows.sort(key=lambda row: row["alpha"])
                axis.plot(
                    [row["alpha"] for row in pair_rows],
                    [row[metric] for row in pair_rows],
                    color=color,
                    alpha=0.18,
                    linewidth=1.0,
                )

            alphas = sorted({row["alpha"] for row in architecture_rows})
            means = [
                np.mean(
                    [
                        row[metric]
                        for row in architecture_rows
                        if row["alpha"] == alpha
                    ]
                )
                for alpha in alphas
            ]
            axis.plot(
                alphas,
                means,
                color=color,
                linewidth=2.8,
                label=f"{architecture} mean",
            )

        axis.set_title(title)
        axis.set_xlabel("Interpolation coefficient α")
        axis.grid(alpha=0.25)

    axes[0].set_ylabel("MSE")
    axes[1].set_ylabel("Normalized error")
    axes[1].set_yscale("symlog", linthresh=1e-14)
    axes[0].legend()
    axes[1].legend()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    if args.num_alphas < 2:
        raise ValueError("--num_alphas must be at least 2")
    if len(args.seeds) < 2:
        raise ValueError("At least two seeds are required")

    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = evaluate_interpolations(args, device)

    csv_path = args.output_dir / "interpolation_results.csv"
    plot_path = args.output_dir / "interpolation_plot.png"
    save_csv(rows, csv_path)
    plot_results(rows, plot_path)
    print(f"Saved {len(rows)} rows to {csv_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()

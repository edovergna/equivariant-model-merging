import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from interpolate import (
    build_pair_statistics,
    evaluate_interpolations,
    plot_results,
    resolve_device,
    save_csv,
    summarize_barriers,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare merging behavior across intermediate checkpoints."
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=Path,
        default=Path("results/first_experiment/checkpoints"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/first_experiment/intermediate_analysis"),
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=("equivariant", "non_equivariant"),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("linear", "aligned", "ensemble"),
        default=("linear", "aligned", "ensemble"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=tuple(range(20)))
    parser.add_argument("--epochs", nargs="*", type=int)
    parser.add_argument("--num_alphas", type=int, default=21)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def discover_common_epochs(checkpoints_dir, architectures, seeds):
    epoch_sets = []
    for architecture in architectures:
        for seed in seeds:
            intermediate_dir = (
                checkpoints_dir / architecture / f"seed_{seed}" / "intermediate"
            )
            epochs = {
                int(path.stem.removeprefix("epoch_"))
                for path in intermediate_dir.glob("epoch_*.pth")
            }
            epoch_sets.append(epochs)
    return sorted(set.intersection(*epoch_sets)) if epoch_sets else []


def plot_training_summary(summary_rows, output_path):
    panels = (
        ("mse_endpoint_mean", "Endpoint test MSE"),
        ("mse_barrier", "Test MSE barrier"),
        ("equivariance_endpoint_mean", "Endpoint equivariance error"),
        ("equivariance_barrier", "Equivariance-error barrier"),
    )
    colors = {"equivariant": "tab:blue", "non_equivariant": "tab:orange"}
    line_styles = {"linear": "-", "aligned": "--", "ensemble": ":"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    for axis, (metric, title) in zip(axes.flat, panels):
        metric_rows = [row for row in summary_rows if row["metric"] == metric]
        groups = sorted(
            {(row["architecture"], row["method"]) for row in metric_rows}
        )
        for architecture, method in groups:
            rows = [
                row
                for row in metric_rows
                if row["architecture"] == architecture and row["method"] == method
            ]
            rows.sort(key=lambda row: row["checkpoint_epoch"])
            epochs = [row["checkpoint_epoch"] for row in rows]
            color = colors[architecture]
            lower = np.maximum(
                [row["bootstrap_95_ci_lower"] for row in rows],
                1e-16,
            )
            upper = np.maximum(
                [row["bootstrap_95_ci_upper"] for row in rows],
                1e-16,
            )
            means = np.maximum([row["mean"] for row in rows], 1e-16)
            axis.fill_between(
                epochs,
                lower,
                upper,
                color=color,
                alpha=0.08,
                linewidth=0,
            )
            axis.plot(
                epochs,
                means,
                color=color,
                linestyle=line_styles[method],
                linewidth=2.2,
                marker="o",
                markersize=3,
                label=f"{architecture} {method}",
            )

        axis.set_title(title)
        axis.set_xlabel("Training epoch")
        axis.set_yscale("log")
        axis.grid(alpha=0.25)

    axes[0, 0].legend(fontsize=8)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    common_epochs = discover_common_epochs(
        args.checkpoints_dir,
        args.architectures,
        args.seeds,
    )
    if args.epochs is not None:
        requested_epochs = set(args.epochs)
        common_epochs = [epoch for epoch in common_epochs if epoch in requested_epochs]
    if not common_epochs:
        raise FileNotFoundError(
            "No requested intermediate epochs are available for every architecture "
            "and seed. Retrain with --save_epochs first."
        )

    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    all_pair_statistics = []
    all_summaries = []

    print(f"Analyzing common checkpoint epochs: {common_epochs}")
    for epoch in common_epochs:
        interpolation_args = SimpleNamespace(
            checkpoints_dir=args.checkpoints_dir,
            checkpoint_name=f"intermediate/epoch_{epoch}.pth",
            architectures=args.architectures,
            methods=args.methods,
            seeds=args.seeds,
            num_alphas=args.num_alphas,
            data_seed=args.data_seed,
            batch_size=args.batch_size,
            hidden_dim=8,
        )
        rows = evaluate_interpolations(interpolation_args, device)
        pair_statistics = build_pair_statistics(rows)
        summaries = summarize_barriers(
            pair_statistics,
            num_bootstrap=args.bootstrap_samples,
            random_seed=args.bootstrap_seed,
        )
        for collection in (rows, pair_statistics, summaries):
            for row in collection:
                row["checkpoint_epoch"] = epoch
        all_rows.extend(rows)
        all_pair_statistics.extend(pair_statistics)
        all_summaries.extend(summaries)
        plot_results(
            rows,
            plot_dir / f"epoch_{epoch}_interpolation.png",
            num_bootstrap=args.bootstrap_samples,
            random_seed=args.bootstrap_seed,
        )

    save_csv(all_rows, args.output_dir / "intermediate_interpolation_results.csv")
    save_csv(
        all_pair_statistics,
        args.output_dir / "intermediate_pair_statistics.csv",
    )
    save_csv(all_summaries, args.output_dir / "intermediate_summary.csv")
    plot_training_summary(
        all_summaries,
        args.output_dir / "merging_over_training.png",
    )
    print(f"Saved intermediate analysis to {args.output_dir}")


if __name__ == "__main__":
    main()

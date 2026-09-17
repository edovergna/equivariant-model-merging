import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate interpolation summaries from a hidden-width sweep."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("results/capacity_sweep"),
    )
    parser.add_argument("--widths", nargs="+", type=int, required=True)
    return parser.parse_args()


def load_rows(input_dir, widths):
    rows = []
    for hidden_dim in widths:
        path = input_dir / f"width_{hidden_dim}" / "interpolation_barrier_summary.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing capacity result: {path}")
        with path.open(newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                rows.append(
                    {
                        **row,
                        "hidden_dim": hidden_dim,
                        "num_parameters": 16 * hidden_dim,
                        "mean": float(row["mean"]),
                        "median": float(row["median"]),
                        "std": float(row["std"]),
                        "bootstrap_95_ci_lower": float(
                            row["bootstrap_95_ci_lower"]
                        ),
                        "bootstrap_95_ci_upper": float(
                            row["bootstrap_95_ci_upper"]
                        ),
                    }
                )
    return rows


def save_rows(rows, path):
    fieldnames = (
        "hidden_dim",
        "num_parameters",
        "architecture",
        "method",
        "metric",
        "num_seeds",
        "num_pairs",
        "mean",
        "median",
        "std",
        "bootstrap_95_ci_lower",
        "bootstrap_95_ci_upper",
    )
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({name: row[name] for name in fieldnames} for row in rows)


def matching_rows(rows, architecture, method, metric):
    selected = [
        row
        for row in rows
        if row["architecture"] == architecture
        and row["method"] == method
        and row["metric"] == metric
    ]
    return sorted(selected, key=lambda row: row["num_parameters"])


def plot_capacity(rows, path):
    architectures = ("equivariant", "non_equivariant")
    colors = {"equivariant": "tab:blue", "non_equivariant": "tab:orange"}
    labels = {"equivariant": "hard equivariant", "non_equivariant": "augmented dense"}
    methods = ("linear", "aligned", "phase_aligned", "ensemble")
    line_styles = {
        "linear": "-",
        "aligned": "--",
        "phase_aligned": "-.",
        "ensemble": ":",
    }
    panels = (
        ("mse_endpoint_mean", "Endpoint test MSE", False),
        ("mse_barrier", "Test-MSE barrier", True),
        ("equivariance_endpoint_mean", "Endpoint equivariance error", False),
        ("equivariance_barrier", "Equivariance-error barrier", True),
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    for axis, (metric, title, show_methods) in zip(axes.flat, panels):
        plotted_methods = methods if show_methods else ("aligned",)
        for architecture in architectures:
            for method in plotted_methods:
                selected = matching_rows(rows, architecture, method, metric)
                if not selected:
                    continue
                x = [row["num_parameters"] for row in selected]
                y = [row["mean"] for row in selected]
                lower = [row["bootstrap_95_ci_lower"] for row in selected]
                upper = [row["bootstrap_95_ci_upper"] for row in selected]
                label = labels[architecture]
                if show_methods:
                    label += f" — {method}"
                axis.fill_between(x, lower, upper, color=colors[architecture], alpha=0.1)
                axis.plot(
                    x,
                    y,
                    marker="o",
                    color=colors[architecture],
                    linestyle=line_styles[method],
                    linewidth=2,
                    label=label,
                )
        axis.set_title(title)
        axis.set_xlabel("Trainable parameters (16 × hidden width)")
        axis.set_xscale("log", base=2)
        axis.set_yscale("symlog", linthresh=1e-12)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)

    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    if any(width < 1 for width in args.widths):
        raise ValueError("All widths must be positive")
    rows = load_rows(args.input_dir, args.widths)
    summary_path = args.input_dir / "capacity_summary.csv"
    plot_path = args.input_dir / "capacity_sweep.png"
    save_rows(rows, summary_path)
    plot_capacity(rows, plot_path)
    print(f"Saved capacity summary to {summary_path}")
    print(f"Saved capacity plot to {plot_path}")


if __name__ == "__main__":
    main()

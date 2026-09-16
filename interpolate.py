import argparse
import csv
from functools import lru_cache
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
        "--checkpoint_name",
        default="model.pth",
        help="Checkpoint path relative to each seed directory.",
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
    parser.add_argument("--num_alphas", type=int, default=21)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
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


def _hidden_weight_keys(architecture):
    if architecture == "equivariant":
        return "conv1.conv.weight", "conv2.conv.weight"
    if architecture == "non_equivariant":
        return "net.0.weight", "net.2.weight"
    raise ValueError(f"Unknown architecture: {architecture}")


def _minimum_cost_assignment(cost_matrix):
    """Solve the small hidden-unit assignment problem without extra dependencies."""
    hidden_size = cost_matrix.shape[0]

    @lru_cache(maxsize=None)
    def solve(hidden_index, used_mask):
        if hidden_index == hidden_size:
            return 0.0, ()

        best_cost = float("inf")
        best_assignment = None
        for candidate_index in range(hidden_size):
            if used_mask & (1 << candidate_index):
                continue
            tail_cost, tail_assignment = solve(
                hidden_index + 1,
                used_mask | (1 << candidate_index),
            )
            total_cost = float(cost_matrix[hidden_index, candidate_index]) + tail_cost
            if total_cost < best_cost:
                best_cost = total_cost
                best_assignment = (candidate_index,) + tail_assignment
        return best_cost, best_assignment

    return solve(0, 0)[1]


def align_hidden_units(state_a, state_b, architecture):
    """Align state_b to state_a using hidden permutations and tanh sign flips."""
    incoming_key, outgoing_key = _hidden_weight_keys(architecture)
    incoming_a = state_a[incoming_key]
    incoming_b = state_b[incoming_key]
    outgoing_a = state_a[outgoing_key]
    outgoing_b = state_b[outgoing_key]
    hidden_size = incoming_a.shape[0]

    costs = torch.empty(hidden_size, hidden_size)
    signs = torch.empty(hidden_size, hidden_size)
    for index_a in range(hidden_size):
        vector_a = torch.cat(
            (
                incoming_a[index_a].reshape(-1),
                outgoing_a[:, index_a].reshape(-1),
            )
        )
        for index_b in range(hidden_size):
            vector_b = torch.cat(
                (
                    incoming_b[index_b].reshape(-1),
                    outgoing_b[:, index_b].reshape(-1),
                )
            )
            positive_cost = torch.sum((vector_a - vector_b) ** 2)
            negative_cost = torch.sum((vector_a + vector_b) ** 2)
            if positive_cost <= negative_cost:
                costs[index_a, index_b] = positive_cost
                signs[index_a, index_b] = 1.0
            else:
                costs[index_a, index_b] = negative_cost
                signs[index_a, index_b] = -1.0

    assignment = _minimum_cost_assignment(costs)
    aligned_state = {name: value.clone() for name, value in state_b.items()}
    for index_a, index_b in enumerate(assignment):
        sign = signs[index_a, index_b].to(incoming_b)
        aligned_state[incoming_key][index_a] = sign * incoming_b[index_b]
        aligned_state[outgoing_key][:, index_a] = sign * outgoing_b[:, index_b]
    return aligned_state


class OutputEnsemble(nn.Module):
    def __init__(self, model_a, model_b):
        super().__init__()
        self.model_a = model_a
        self.model_b = model_b
        self.alpha = 0.0

    def forward(self, x):
        return (1.0 - self.alpha) * self.model_a(x) + self.alpha * self.model_b(x)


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
            seed: (
                args.checkpoints_dir
                / architecture
                / f"seed_{seed}"
                / args.checkpoint_name
            )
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
            state_a = states[seed_a]
            state_b = states[seed_b]
            aligned_state_b = None

            for method in args.methods:
                if method == "ensemble":
                    model_a = build_model(architecture).to(device)
                    model_b = build_model(architecture).to(device)
                    model_a.load_state_dict(state_a)
                    model_b.load_state_dict(state_b)
                    model = OutputEnsemble(model_a, model_b).to(device)
                else:
                    model = build_model(architecture).to(device)
                    if method == "aligned" and aligned_state_b is None:
                        aligned_state_b = align_hidden_units(
                            state_a,
                            state_b,
                            architecture,
                        )
                    interpolation_target = (
                        aligned_state_b if method == "aligned" else state_b
                    )

                for alpha in alphas:
                    if method == "ensemble":
                        model.alpha = float(alpha)
                    else:
                        interpolated_state = interpolate_state_dict(
                            state_a,
                            interpolation_target,
                            float(alpha),
                        )
                        model.load_state_dict(interpolated_state)
                    test_mse = evaluate(model, test_loader, criterion, device)
                    equiv_error = equivariance_error(model, test_loader, device)
                    rows.append(
                        {
                            "architecture": architecture,
                            "method": method,
                            "seed_a": seed_a,
                            "seed_b": seed_b,
                            "alpha": float(alpha),
                            "test_mse": test_mse,
                            "equivariance_error": equiv_error,
                        }
                    )
                print(
                    f"Completed {architecture} {method} pair ({seed_a}, {seed_b})"
                )

    return rows


def save_csv(rows, output_path):
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def build_pair_statistics(rows):
    pair_statistics = []
    architectures = list(dict.fromkeys(row["architecture"] for row in rows))

    for architecture in architectures:
        architecture_rows = [
            row for row in rows if row["architecture"] == architecture
        ]
        methods = list(dict.fromkeys(row["method"] for row in architecture_rows))
        for method in methods:
            method_rows = [
                row for row in architecture_rows if row["method"] == method
            ]
            pairs = sorted(
                {(row["seed_a"], row["seed_b"]) for row in method_rows}
            )
            for seed_a, seed_b in pairs:
                pair_rows = [
                    row
                    for row in method_rows
                    if row["seed_a"] == seed_a and row["seed_b"] == seed_b
                ]
                pair_rows.sort(key=lambda row: row["alpha"])
                first, last = pair_rows[0], pair_rows[-1]
                max_mse_row = max(pair_rows, key=lambda row: row["test_mse"])
                max_equiv_row = max(
                    pair_rows, key=lambda row: row["equivariance_error"]
                )
                mse_endpoint_max = max(first["test_mse"], last["test_mse"])
                mse_endpoint_mean = 0.5 * (
                    first["test_mse"] + last["test_mse"]
                )
                equiv_endpoint_max = max(
                    first["equivariance_error"], last["equivariance_error"]
                )
                equiv_endpoint_mean = 0.5 * (
                    first["equivariance_error"]
                    + last["equivariance_error"]
                )
                pair_statistics.append(
                    {
                        "architecture": architecture,
                        "method": method,
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "mse_endpoint_mean": mse_endpoint_mean,
                        "mse_endpoint_max": mse_endpoint_max,
                        "mse_path_max": max_mse_row["test_mse"],
                        "mse_path_max_alpha": max_mse_row["alpha"],
                        "mse_barrier": max_mse_row["test_mse"] - mse_endpoint_max,
                        "equivariance_endpoint_mean": equiv_endpoint_mean,
                        "equivariance_endpoint_max": equiv_endpoint_max,
                        "equivariance_path_max": max_equiv_row[
                            "equivariance_error"
                        ],
                        "equivariance_path_max_alpha": max_equiv_row["alpha"],
                        "equivariance_barrier": (
                            max_equiv_row["equivariance_error"]
                            - equiv_endpoint_max
                        ),
                    }
                )

    return pair_statistics


def make_seed_bootstrap_weights(
    seeds,
    pairs,
    num_bootstrap=2000,
    random_seed=0,
):
    """Return pair weights from resampling seeds, preserving pair dependence."""
    seeds = sorted(seeds)
    seed_indices = {seed: index for index, seed in enumerate(seeds)}
    rng = np.random.default_rng(random_seed)
    counts = rng.multinomial(
        len(seeds),
        np.full(len(seeds), 1.0 / len(seeds)),
        size=num_bootstrap,
    )
    first_indices = np.array([seed_indices[pair[0]] for pair in pairs])
    second_indices = np.array([seed_indices[pair[1]] for pair in pairs])
    weights = counts[:, first_indices] * counts[:, second_indices]
    return weights[weights.sum(axis=1) > 0]


def bootstrap_mean_interval(values, bootstrap_weights):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    bootstrap_means = bootstrap_weights @ values
    bootstrap_means /= bootstrap_weights.sum(axis=1, keepdims=True)
    lower, upper = np.quantile(bootstrap_means, (0.025, 0.975), axis=0)
    return lower, upper


def summarize_barriers(
    pair_statistics,
    num_bootstrap=2000,
    random_seed=0,
):
    summary_rows = []
    architectures = list(
        dict.fromkeys(row["architecture"] for row in pair_statistics)
    )

    for architecture in architectures:
        architecture_rows = [
            row for row in pair_statistics if row["architecture"] == architecture
        ]
        methods = list(dict.fromkeys(row["method"] for row in architecture_rows))
        for method in methods:
            method_rows = [
                row for row in architecture_rows if row["method"] == method
            ]
            pairs = [(row["seed_a"], row["seed_b"]) for row in method_rows]
            seeds = sorted({seed for pair in pairs for seed in pair})
            weights = make_seed_bootstrap_weights(
                seeds,
                pairs,
                num_bootstrap=num_bootstrap,
                random_seed=random_seed,
            )

            for metric in (
                "mse_endpoint_mean",
                "mse_barrier",
                "equivariance_endpoint_mean",
                "equivariance_barrier",
            ):
                values = np.array([row[metric] for row in method_rows])
                lower, upper = bootstrap_mean_interval(values, weights)
                summary_rows.append(
                    {
                        "architecture": architecture,
                        "method": method,
                        "metric": metric,
                        "num_seeds": len(seeds),
                        "num_pairs": len(pairs),
                        "mean": float(np.mean(values)),
                        "median": float(np.median(values)),
                        "std": float(np.std(values, ddof=1)),
                        "bootstrap_95_ci_lower": float(lower[0]),
                        "bootstrap_95_ci_upper": float(upper[0]),
                    }
                )

    return summary_rows


def plot_results(
    rows,
    output_path,
    num_bootstrap=2000,
    random_seed=0,
):
    metrics = (
        ("test_mse", "Test MSE"),
        ("equivariance_error", "Normalized equivariance error"),
    )
    colors = {"equivariant": "tab:blue", "non_equivariant": "tab:orange"}
    line_styles = {"linear": "-", "aligned": "--", "ensemble": ":"}
    architectures = list(dict.fromkeys(row["architecture"] for row in rows))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    for axis, (metric, title) in zip(axes, metrics):
        for architecture in architectures:
            architecture_rows = [
                row for row in rows if row["architecture"] == architecture
            ]
            methods = list(
                dict.fromkeys(row["method"] for row in architecture_rows)
            )
            for method in methods:
                method_rows = [
                    row for row in architecture_rows if row["method"] == method
                ]
                pairs = sorted(
                    {(row["seed_a"], row["seed_b"]) for row in method_rows}
                )
                seeds = sorted({seed for pair in pairs for seed in pair})
                color = colors.get(architecture)
                line_style = line_styles[method]
                line_alpha = min(0.12, 2.0 / len(pairs))

                for seed_a, seed_b in pairs:
                    pair_rows = [
                        row
                        for row in method_rows
                        if row["seed_a"] == seed_a and row["seed_b"] == seed_b
                    ]
                    pair_rows.sort(key=lambda row: row["alpha"])
                    axis.plot(
                        [row["alpha"] for row in pair_rows],
                        [row[metric] for row in pair_rows],
                        color=color,
                        linestyle=line_style,
                        alpha=line_alpha,
                        linewidth=0.8,
                    )

                alphas = sorted({row["alpha"] for row in method_rows})
                value_lookup = {
                    (row["seed_a"], row["seed_b"], row["alpha"]): row[metric]
                    for row in method_rows
                }
                values = np.array(
                    [
                        [
                            value_lookup[(seed_a, seed_b, alpha)]
                            for alpha in alphas
                        ]
                        for seed_a, seed_b in pairs
                    ]
                )
                means = np.mean(values, axis=0)
                weights = make_seed_bootstrap_weights(
                    seeds,
                    pairs,
                    num_bootstrap=num_bootstrap,
                    random_seed=random_seed,
                )
                lower, upper = bootstrap_mean_interval(values, weights)
                axis.fill_between(
                    alphas,
                    lower,
                    upper,
                    color=color,
                    alpha=0.08,
                    linewidth=0,
                )
                axis.plot(
                    alphas,
                    means,
                    color=color,
                    linestyle=line_style,
                    linewidth=2.5,
                    label=f"{architecture} {method}",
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
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap_samples must be positive")

    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = evaluate_interpolations(args, device)
    pair_statistics = build_pair_statistics(rows)
    barrier_summary = summarize_barriers(
        pair_statistics,
        num_bootstrap=args.bootstrap_samples,
        random_seed=args.bootstrap_seed,
    )

    csv_path = args.output_dir / "interpolation_results.csv"
    pair_statistics_path = args.output_dir / "interpolation_pair_statistics.csv"
    barrier_summary_path = args.output_dir / "interpolation_barrier_summary.csv"
    plot_path = args.output_dir / "interpolation_plot.png"
    save_csv(rows, csv_path)
    save_csv(pair_statistics, pair_statistics_path)
    save_csv(barrier_summary, barrier_summary_path)
    plot_results(
        rows,
        plot_path,
        num_bootstrap=args.bootstrap_samples,
        random_seed=args.bootstrap_seed,
    )
    print(f"Saved {len(rows)} rows to {csv_path}")
    print(f"Saved {len(pair_statistics)} pair statistics to {pair_statistics_path}")
    print(f"Saved barrier summary to {barrier_summary_path}")
    for summary in barrier_summary:
        print(
            f"{summary['architecture']} {summary['method']} "
            f"{summary['metric']}: "
            f"mean={summary['mean']:.6g}, median={summary['median']:.6g}, "
            f"std={summary['std']:.6g}, "
            f"seed-bootstrap 95% CI=[{summary['bootstrap_95_ci_lower']:.6g}, "
            f"{summary['bootstrap_95_ci_upper']:.6g}]"
        )
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()

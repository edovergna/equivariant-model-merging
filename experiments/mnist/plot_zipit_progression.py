"""Plot the three ZipIt variants used in the independent-seed experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PAIRS = ("pair_0_1", "pair_2_3", "pair_4_5", "pair_6_7", "pair_8_9")


def load(directory: Path) -> dict[str, list[float]]:
    result = {name: [] for name in ("accuracy", "cross_entropy", "invariance_error")}
    for pair in PAIRS:
        with (directory / pair / "metrics.json").open() as handle:
            metrics = json.load(handle)["metrics"]
        for name in result:
            result[name].append(metrics[name])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--field-source", type=Path,
        default=ROOT / "results/mnist/zipit_10seeds_disjoint_branch0/eq")
    parser.add_argument(
        "--variant-source", type=Path,
        default=ROOT / "results/mnist/zipit_eq_10seeds_disjoint_branch0")
    parser.add_argument("--group", choices=("C4", "D4"), default="C4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.variant_source / "eq_zipit_progression_10seeds.png"
              if args.output is None else args.output)
    methods = [
        ("Field-wise\n(no gauge)", load(args.field_source)),
        ("Channel-wise\n(unconstrained)",
         load_variant(args.variant_source, "basic_channel")),
        ("Field-wise\n(group-aware)",
         load_variant(args.variant_source, "phase_equivariant")),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ("#7f8c8d", "#e15b64", "#4f94c4")
    specifications = (
        ("accuracy", "Validation accuracy", False),
        ("cross_entropy", "Validation cross-entropy", False),
        ("invariance_error", "Output invariance error", True),
    )
    positions = np.arange(len(methods))
    labels = [label for label, _ in methods]
    for axis, (metric, title, logarithmic) in zip(axes, specifications):
        values = np.asarray([data[metric] for _, data in methods])
        means = values.mean(axis=1)
        standard_deviations = values.std(axis=1, ddof=1)
        axis.bar(positions, means, yerr=standard_deviations, capsize=4,
                 color=colors, alpha=0.92)
        for index, observations in enumerate(values):
            offsets = np.linspace(-0.045, 0.045, len(observations))
            axis.scatter(index + offsets, observations, color="black", s=20, zorder=3)
        axis.set_title(title)
        axis.set_xticks(positions, labels)
        axis.grid(axis="y", alpha=0.25)
        if logarithmic:
            axis.set_yscale("log")
    group_label = args.group.replace("4", "_4")
    figure.suptitle(
        rf"ZipIt variants for independently initialized ${group_label}$-equivariant models")
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def load_variant(directory: Path, variant: str) -> dict[str, list[float]]:
    result = {name: [] for name in ("accuracy", "cross_entropy", "invariance_error")}
    for pair in PAIRS:
        with (directory / pair / variant / "metrics.json").open() as handle:
            metrics = json.load(handle)["metrics"]
        for name in result:
            result[name].append(metrics[name])
    return result


if __name__ == "__main__":
    main()

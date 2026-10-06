"""Plot layerwise gauge choices for a locked five-pair ZipIt experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PAIRS = ("pair_0_1", "pair_2_3", "pair_4_5", "pair_6_7", "pair_8_9")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=ROOT / "results/mnist/zipit_eq_10seeds_disjoint_branch0")
    parser.add_argument("--group", choices=("C4", "D4"), default="C4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.source / "phase_diagnostics_10seeds.png"
              if args.output is None else args.output)
    records = []
    for pair in PAIRS:
        path = args.source / pair / "phase_equivariant" / "matching.json"
        records.append(json.loads(path.read_text())["layers"])
    layers = len(records[0])
    phase_fraction = np.asarray([
        [row[layer]["nonzero_phase_merges"] / len(row[layer]["history"])
         for layer in range(layers)] for row in records
    ])
    fixed = np.asarray([[row[layer]["fixed_phase_correlation_mean"]
                         for layer in range(layers)] for row in records])
    best = np.asarray([[row[layer]["best_phase_correlation_mean"]
                        for layer in range(layers)] for row in records])

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    positions = np.arange(1, layers + 1)
    axes[0].errorbar(positions, phase_fraction.mean(0), yerr=phase_fraction.std(0, ddof=1),
                     marker="o", capsize=4, color="#4f94c4")
    axes[0].set(title="Non-identity gauge choices", xlabel="Equivariant layer",
                ylabel="Fraction of field merges", ylim=(0, 1))
    group_order = 4 if args.group == "C4" else 8
    axes[1].plot(positions, fixed.mean(0), marker="o", label="Fixed gauge")
    axes[1].plot(positions, best.mean(0), marker="o",
                 label=f"Best of {group_order} gauges")
    axes[1].fill_between(positions, fixed.mean(0) - fixed.std(0, ddof=1),
                         fixed.mean(0) + fixed.std(0, ddof=1), alpha=0.15)
    axes[1].fill_between(positions, best.mean(0) - best.std(0, ddof=1),
                         best.mean(0) + best.std(0, ddof=1), alpha=0.15)
    axes[1].set(title="Activation correlation", xlabel="Equivariant layer",
                ylabel="Mean field correlation")
    axes[1].legend()
    for axis in axes:
        axis.set_xticks(positions)
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"Layerwise {args.group} gauge diagnostics across five independent model pairs")
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()

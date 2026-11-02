"""Pinned upstream classification architectures with a width-matched CNN."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / ".deps/sem_seg_s2cnn"
REVISION = "9a7093e28704cc3c317fa68d4f41ae3ef461c93d"


@lru_cache(None)
def reference(name):
    path = UPSTREAM / "examples/mnist" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"spherical_reference_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(family, bandwidth=30, num_classes=10):
    if not isinstance(num_classes, int) or not 2 <= num_classes <= 10:
        raise ValueError("num_classes must be an integer between 2 and 10")
    spherical = reference("run").S2ConvNet_deep(bandwidth=bandwidth)
    if num_classes != 10:
        spherical.linear[-1] = nn.Linear(spherical.linear[-1].in_features, num_classes)
    count = lambda model: sum(p.numel() for p in model.parameters())
    target = count(spherical)
    size = ((2 * bandwidth - 5) // 3 + 1 - 5) // 3 + 1
    if family == "s2cnn":
        return spherical, {
            "parameters": target,
            "architecture": "upstream S2ConvNet_deep",
            "bandwidth": bandwidth,
            "num_classes": num_classes,
        }
    if family != "cnn" or size < 1:
        raise ValueError("CNN requires a bandwidth large enough for its two 5x5 stride-3 layers")
    widths = min(
        ((a, 2 * a) for a in range(8, 129)),
        key=lambda c: abs(
            26 * c[0]
            + 25 * c[0] * c[1]
            + c[1]
            + c[1] * size * size * num_classes
            + num_classes
            - target
        ),
    )
    model = reference("run_classic").ConvNet()
    a, b = widths
    model.feature_layer[0] = nn.Conv2d(1, a, 5, 3)
    model.feature_layer[2] = nn.Conv2d(a, b, 5, 3)
    model.out_layer = nn.Linear(b * size * size, num_classes)
    return model, {
        "parameters": count(model),
        "s2cnn_parameters": target,
        "architecture": "upstream ConvNet topology; channel widths matched to S2ConvNet_deep",
        "channels": list(widths),
        "parameter_mismatch_fraction": abs(count(model) - target) / target,
        "bandwidth": bandwidth,
        "num_classes": num_classes,
    }

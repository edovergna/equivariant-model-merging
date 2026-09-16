import random

import numpy as np
import torch


def set_seed(seed: int):
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(device: str):
    """Select device for PyTorch."""
    if device == "cpu":
        return torch.device("cpu")
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is not available.")
        return torch.device("cuda")
    elif device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is not available.")
        return torch.device("mps")
    else:
        raise ValueError(f"Unknown device: {device}")


def generate_dataset(
    n_samples: int,
    signal_length: int = 8,
    generator: torch.Generator | None = None,
):
    """Return x, y with shape [n_samples, 1, signal_length].

    x ~ N(0, I)
    y_i = tanh(x_i + 0.5*x_{i-1} - 0.25*x_{i+1}),
    using circular indexing.
    """
    x = torch.randn(n_samples, 1, signal_length, generator=generator)
    y = torch.zeros_like(x)

    for i in range(signal_length):
        y[:, :, i] = torch.tanh(
            x[:, :, i] + 0.5 * x[:, :, (i - 1) % signal_length] - 0.25 * x[:, :, (i + 1) % signal_length]
        )

    return x, y


def augment_batch(x: torch.Tensor, y: torch.Tensor):
    """Concatenate all cyclic shifts of both x and y."""
    signal_length = x.shape[-1]
    x_shifts = [torch.roll(x, shifts=i, dims=-1) for i in range(signal_length)]
    y_shifts = [torch.roll(y, shifts=i, dims=-1) for i in range(signal_length)]
    return torch.cat(x_shifts, dim=0), torch.cat(y_shifts, dim=0)


def count_parameters(model: torch.nn.Module):
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def equivariance_error(model, loader, device):
    """Compute normalized MSE between f(Tx) and T f(x) for a one-step shift."""
    model.eval()
    total_error = 0.0
    total_energy = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_pred = model(x)

        shifted_x = torch.roll(x, shifts=1, dims=-1)
        shifted_y_pred = model(shifted_x)
        expected_shifted_y_pred = torch.roll(y_pred, shifts=1, dims=-1)

        shift_discrepancy = torch.mean(
            (shifted_y_pred - expected_shifted_y_pred) ** 2
        )
        total_error += shift_discrepancy.item() * x.size(0)

        # Compute target energy
        target_energy = torch.mean(y ** 2)
        total_energy += target_energy.item() * x.size(0)

    mean_error = total_error / len(loader.dataset)
    mean_energy = total_energy / len(loader.dataset)

    return mean_error / mean_energy if mean_energy > 0 else float('inf')

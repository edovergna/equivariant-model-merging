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
    elif torch.backend.mps.is_available():
        torch.backends.mps.manual_seed_all(seed)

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


def generate_dataset(n_samples: int, signal_length: int = 8):
    """Return x, y with shape [n_samples, 1, signal_length].

    x ~ N(0, I)
    y_i = tanh(x_i + 0.5*x_{i-1} - 0.25*x_{i+1}),
    using circular indexing.
    """
    x = torch.randn(n_samples, 1, signal_length)
    y = torch.zeros_like(x)

    for i in range(signal_length):
        y[:, :, i] = torch.tanh(
            x[:, :, i] + 0.5 * x[:, :, (i - 1) % signal_length] - 0.25 * x[:, :, (i + 1) % signal_length]
        )

    return x, y


def augment_batch(x: torch.Tensor, y: torch.Tensor):
    """Concatenate all cyclic shifts of both x and y."""
    n_samples, _, signal_length = x.shape
    x_augmented = torch.zeros(n_samples * signal_length, 1, signal_length)
    y_augmented = torch.zeros(n_samples * signal_length, 1, signal_length)

    for i in range(signal_length):
        x_augmented[i * n_samples:(i + 1) * n_samples] = torch.roll(x, shifts=i, dims=2)
        y_augmented[i * n_samples:(i + 1) * n_samples] = torch.roll(y, shifts=i, dims=2)

    return x_augmented, y_augmented


def count_parameters(model: torch.nn.Module):
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def equivariance_error(model, loader, device):
    """Compute mean squared shift discrepancy / mean target energy."""
    model.eval()
    total_error = 0.0
    total_energy = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_pred = model(x)

        # Compute shift discrepancy
        shift_discrepancy = torch.mean((y_pred - torch.roll(y_pred, shifts=1, dims=2)) ** 2)
        total_error += shift_discrepancy.item() * x.size(0)

        # Compute target energy
        target_energy = torch.mean(y ** 2)
        total_energy += target_energy.item() * x.size(0)

    mean_error = total_error / len(loader.dataset)
    mean_energy = total_energy / len(loader.dataset)

    return mean_error / mean_energy if mean_energy > 0 else float('inf')
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models import EquivariantModel, NonEquivariantModel, SharedAmbientModel
from train import fit, evaluate
from utils import (
    set_seed,
    generate_dataset,
    count_parameters,
    equivariance_error,
    select_device,
)


def parse_args():
    """Parse training and checkpoint options."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=(
            "equivariant",
            "non_equivariant",
            "shared_equivariant",
            "shared_augmented",
        ),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=8,
        help="Hidden channels/units. Both models have 16 * hidden_dim parameters.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early-stopping patience; use 0 to disable early stopping.",
    )
    parser.add_argument("--min_delta", type=float, default=1e-6)
    parser.add_argument(
        "--save_epochs",
        nargs="*",
        type=int,
        default=(),
        help="Epochs whose model states are saved under intermediate/.",
    )
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    return parser.parse_args()


def make_loaders(data_seed: int, batch_size: int, train_seed: int = 0):
    """Generate independent train/val/test splits and build loaders.

    Keep data_seed fixed across models and training seeds.
    """
    data_generator = torch.Generator().manual_seed(data_seed)
    split_generator = torch.Generator().manual_seed(data_seed + 1)
    shuffle_generator = torch.Generator().manual_seed(train_seed)

    x, y = generate_dataset(
        n_samples=1000,
        signal_length=8,
        generator=data_generator,
    )
    dataset = TensorDataset(x, y)

    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=split_generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def build_model(model_name: str, hidden_dim: int = 8):
    """Build either model; both have ``16 * hidden_dim`` parameters."""
    if hidden_dim < 1:
        raise ValueError("hidden_dim must be positive")
    if model_name == "equivariant":
        return EquivariantModel(
            in_channels=1,
            out_channels=1,
            hidden_channels=hidden_dim,
        )
    elif model_name == "non_equivariant":
        return NonEquivariantModel(signal_length=8, hidden_dim=hidden_dim)
    elif model_name == "shared_equivariant":
        return SharedAmbientModel(
            signal_length=8,
            hidden_dim=hidden_dim,
            equivariant=True,
        )
    elif model_name == "shared_augmented":
        return SharedAmbientModel(
            signal_length=8,
            hidden_dim=hidden_dim,
            equivariant=False,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def main():
    # 1. Parse arguments and select device.
    # 2. Build loaders using data_seed.
    # 3. Set training seed and initialize model.
    # 4. Create optimizer and MSE loss.
    # 5. Fit, augmenting only the dense non-equivariant model.
    # 6. Measure test MSE and equivariance error.
    # 7. Save checkpoint, configuration, history, and metrics.
    args = parse_args()
    if args.patience < 0:
        raise ValueError("--patience must be non-negative")
    if args.min_delta < 0:
        raise ValueError("--min_delta must be non-negative")
    if args.hidden_dim < 1:
        raise ValueError("--hidden_dim must be positive")
    if any(epoch < 0 for epoch in args.save_epochs):
        raise ValueError("--save_epochs values must be non-negative")
    device = select_device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    train_loader, val_loader, test_loader = make_loaders(
        data_seed=args.data_seed,
        batch_size=args.batch_size,
        train_seed=args.seed,
    )

    set_seed(args.seed)
    model = build_model(args.model, hidden_dim=args.hidden_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_epochs = set(args.save_epochs)
    intermediate_dir = output_dir / "intermediate"
    if save_epochs and intermediate_dir.is_dir():
        for old_checkpoint in intermediate_dir.glob("epoch_*.pth"):
            old_checkpoint.unlink()

    def save_intermediate_checkpoint(epoch, current_model):
        if epoch not in save_epochs:
            return
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            current_model.state_dict(),
            intermediate_dir / f"epoch_{epoch}.pth",
        )

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=args.epochs,
        augment=args.model in ("non_equivariant", "shared_augmented"),
        patience=args.patience or None,
        min_delta=args.min_delta,
        checkpoint_callback=(
            save_intermediate_checkpoint if save_epochs else None
        ),
    )

    test_loss = evaluate(model, test_loader, criterion, device)
    equiv_error = equivariance_error(model, test_loader, device)

    torch.save(model.state_dict(), output_dir / "model.pth")
    torch.save(history, output_dir / "history.pth")
    torch.save(
        {
            **vars(args),
            "device": str(device),
            "num_parameters": count_parameters(model),
            "effective_num_parameters": getattr(
                model,
                "effective_num_parameters",
                count_parameters(model),
            ),
        },
        output_dir / "config.pth",
    )
    torch.save(
        {
            "test_loss": test_loss,
            "equiv_error": equiv_error,
        },
        output_dir / "metrics.pth",
    )

    print(
        f"{args.model} seed={args.seed} test_mse={test_loss:.6g} "
        f"equivariance_error={equiv_error:.6g}"
    )


if __name__ == "__main__":
    main()

from copy import deepcopy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils import augment_batch


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    augment: bool = True,
):
    """Train for one epoch; return average training loss."""
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        original_batch_size = x.size(0)

        if augment:
            x, y = augment_batch(x, y)

        optimizer.zero_grad()
        y_pred = model(x)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()

        # The augmented loss is already averaged over every cyclic shift.
        total_loss += loss.item() * original_batch_size

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
):
    """Evaluate in model.eval() mode; return average loss."""
    model.eval()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_pred = model(x)
        loss = criterion(y_pred, y)
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs: int,
    augment: bool = True,
):
    """Train, track losses, and restore the best validation checkpoint.

    Return training history.
    """
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, augment)
        val_loss = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = deepcopy(model.state_dict())

        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # Restore the best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return history

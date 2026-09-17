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
        if hasattr(model, "project_gradients"):
            model.project_gradients()
        optimizer.step()
        if hasattr(model, "project_parameters"):
            model.project_parameters()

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
    patience: int | None = None,
    min_delta: float = 0.0,
    checkpoint_callback=None,
):
    """Train with optional early stopping and restore the best validation state.

    Return training history.
    """
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    early_stopping_val_loss = float("inf")
    best_model_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    if checkpoint_callback is not None:
        checkpoint_callback(0, model)

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, augment)
        val_loss = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if checkpoint_callback is not None:
            checkpoint_callback(epoch + 1, model)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1

        if val_loss < early_stopping_val_loss - min_delta:
            early_stopping_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if patience is not None and epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}; "
                f"best validation loss was {best_val_loss:.6g} "
                f"at epoch {best_epoch}."
            )
            break

    # Restore the best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    history["best_epoch"] = best_epoch
    history["stopped_epoch"] = len(history["train_loss"])
    return history

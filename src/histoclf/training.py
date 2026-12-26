"""Training loop with early stopping."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from histoclf.config import TrainConfig
from histoclf.inference import autocast, predict

History = dict[str, list[float]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[float, float]:
    """Return the mean loss and the weighted F1 score over the epoch."""
    model.train()
    total_loss = 0.0
    predictions, targets = [], []

    for inputs, labels, _ in loader:
        inputs = [x.to(device, non_blocking=True) for x in inputs]
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            logits = model(*inputs)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(labels)
        predictions.append(logits.argmax(dim=1).cpu())
        targets.append(labels.cpu())

    f1 = f1_score(torch.cat(targets), torch.cat(predictions), average="weighted")
    return total_loss / len(loader.dataset), float(f1)


def validate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    """Return the loss and the weighted F1 score on a labeled dataset."""
    result = predict(model, loader, device)
    loss = criterion(result.logits, result.labels).item()
    f1 = f1_score(result.labels, result.logits.argmax(dim=1), average="weighted")
    return loss, float(f1)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
    checkpoint_path: str | Path,
) -> tuple[History, int]:
    """Train the model and leave it with the weights of its best epoch.

    The best epoch is the one that optimizes ``config.monitor``. Its weights are also written to
    ``checkpoint_path``. Returns the training history and the (1-based) best epoch.
    """
    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history: History = {"train_loss": [], "train_f1": [], "val_loss": [], "val_f1": []}
    sign = 1 if config.monitor == "val_f1" else -1
    best_score, best_epoch = float("-inf"), 0

    for epoch in range(1, config.epochs + 1):
        train_loss, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_f1 = validate(model, val_loader, criterion, device)
        epoch_metrics = (train_loss, train_f1, val_loss, val_f1)
        for values, value in zip(history.values(), epoch_metrics, strict=True):
            values.append(value)
        print(
            f"Epoch {epoch:3d}/{config.epochs} | "
            f"Train: loss={train_loss:.4f}, F1={train_f1:.4f} | "
            f"Val: loss={val_loss:.4f}, F1={val_f1:.4f}"
        )

        score = sign * history[config.monitor][-1]
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint_path)
        elif config.patience and epoch - best_epoch >= config.patience:
            print(f"Early stopping after epoch {epoch}")
            break

    if best_epoch == 0:
        raise RuntimeError(f"{config.monitor} was never a valid number, nothing was saved")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    print(f"Restored epoch {best_epoch} ({config.monitor}={sign * best_score:.4f})")
    return history, best_epoch

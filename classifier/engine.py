"""Training and evaluation loops."""

from __future__ import annotations

import torch
import torch.nn as nn


def train_one_epoch(model, loader, optimizer, device, criterion=None) -> tuple[float, float]:
    criterion = criterion or nn.CrossEntropyLoss(label_smoothing=0.1)
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (predicted labels, true labels) for a whole loader."""
    model.eval()
    preds, targets = [], []
    for images, labels in loader:
        preds.append(model(images.to(device)).argmax(1).cpu())
        targets.append(labels)
    return torch.cat(preds), torch.cat(targets)


def accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    return (preds == targets).float().mean().item()


def confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    cm.index_put_((targets, preds), torch.ones_like(targets), accumulate=True)
    return cm  # rows = true class, columns = predicted class


def per_class_accuracy(cm: torch.Tensor) -> torch.Tensor:
    return cm.diag().float() / cm.sum(1).clamp(min=1).float()

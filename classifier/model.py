"""ResNet backbone with a new classification head."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
}


def build_model(num_classes: int, backbone: str = "resnet18", pretrained: bool = True,
                freeze_backbone: bool = True, dropout: float = 0.2) -> nn.Module:
    """Load an ImageNet-pretrained ResNet and replace its final layer.

    freeze_backbone=True trains only the new head (fast, good with very little data).
    Call unfreeze(model) later to fine-tune the whole network with a lower learning rate.
    """
    factory, weights = BACKBONES[backbone]
    model = factory(weights=weights if pretrained else None)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


def unfreeze(model: nn.Module, from_layer: str = "layer3") -> None:
    """Unfreeze the last ResNet stages (from `from_layer` onwards) plus the head."""
    train = False
    for name, module in model.named_children():
        if name == from_layer:
            train = True
        if train or name == "fc":
            for p in module.parameters():
                p.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

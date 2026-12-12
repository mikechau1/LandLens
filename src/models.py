"""Model definitions: a small custom CNN (from scratch) and ImageNet-pretrained ResNet-18.

Both return raw logits of shape [batch, num_classes].
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

MODEL_NAMES = ("cnn", "resnet18")


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 conv -> BatchNorm -> ReLU layers followed by 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Four conv blocks (32-64-128-256 channels) -> global average pool -> dropout -> linear.

    For a 64x64 input the spatial size goes 64 -> 32 -> 16 -> 8 -> 4 before pooling.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


def build_resnet18(num_classes: int = 10, pretrained: bool = True,
                   freeze_backbone: bool = False) -> nn.Module:
    """torchvision ResNet-18 with a new num_classes-way FC head.

    pretrained=True loads ImageNet weights (downloaded once to the torch hub cache).
    freeze_backbone=False (default) fine-tunes all layers; True trains only the new head.
    """
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new head is always trainable
    return model


def build_model(name: str, num_classes: int = 10, pretrained: bool = True,
                freeze_backbone: bool = False, dropout: float = 0.3) -> nn.Module:
    """Build a model by name: 'cnn' or 'resnet18'."""
    if name == "cnn":
        return SmallCNN(num_classes=num_classes, dropout=dropout)
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

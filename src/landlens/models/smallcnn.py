"""Compact convolutional network trained from scratch (the ``smallcnn`` ablation baseline)."""

from collections import OrderedDict

import torch
from torch import nn

WIDTHS: tuple[int, ...] = (32, 64, 128, 256)


class ConvBlock(nn.Sequential):
    """Two ``Conv3x3 -> BatchNorm -> ReLU`` layers, optionally followed by ``MaxPool2d(2)``.

    ReLUs are not in-place so forward/backward hooks on any layer (e.g. for Grad-CAM) see
    the true pre-activation values and do not trip autograd's in-place view checks.
    """

    def __init__(self, in_channels: int, out_channels: int, *, pool: bool) -> None:
        layers: list[nn.Module] = []
        for c_in in (in_channels, out_channels):
            layers += [
                nn.Conv2d(c_in, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
            ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        super().__init__(*layers)


class SmallCNN(nn.Module):
    """VGG-style CNN: four Conv-BN-ReLU blocks, global average pooling, dropout, linear head.

    Block widths are ``(32, 64, 128, 256)``, giving 1,175,786 parameters (about 4.5 MB in
    fp32). Blocks 1-3 halve the spatial size and block 4 does not, so a native ``64x64``
    EuroSAT tile yields an ``8x8`` map from ``features.block4`` — the intended Grad-CAM
    target layer (M5-03). Global average pooling (a plain mean, which unlike
    ``AdaptiveAvgPool2d`` has a deterministic CUDA backward) lets the same weights accept
    any input of at least ``16x16`` (e.g. ``224x224``).
    """

    def __init__(self, num_classes: int = 10, *, dropout: float = 0.0) -> None:
        super().__init__()
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError(f"num_classes must be an int >= 2, got {num_classes!r}")
        if isinstance(dropout, bool) or not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        blocks: OrderedDict[str, nn.Module] = OrderedDict()
        c_in = 3
        for i, width in enumerate(WIDTHS):
            blocks[f"block{i + 1}"] = ConvBlock(c_in, width, pool=i < len(WIDTHS) - 1)
            c_in = width
        self.features = nn.Sequential(blocks)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(WIDTHS[-1], num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).mean(dim=(2, 3))
        return self.classifier(self.dropout(x))

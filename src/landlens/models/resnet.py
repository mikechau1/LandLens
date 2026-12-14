"""ImageNet-pretrained ResNet-18 with a new classification head (transfer-learning model)."""

from collections import OrderedDict

from torch import nn
from torchvision.models import ResNet, ResNet18_Weights, resnet18

IMAGENET_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
RESNET18_FEATURES = 512


def build_resnet18(
    num_classes: int = 10,
    *,
    pretrained: bool = True,
    dropout: float = 0.0,
) -> ResNet:
    """Return torchvision's ResNet-18 with ``fc`` replaced by ``Dropout -> Linear(512, C)``.

    With ``pretrained=True`` the backbone is initialized from ImageNet-1K weights
    (``IMAGENET1K_V1``, downloaded once into the torch hub cache); with ``False`` every
    layer is randomly initialized (the matched pretraining control for H1b/H3a-ctrl).
    The new head is always randomly initialized from PyTorch's global RNG. All parameters
    are trainable (full fine-tuning). ``fc`` is always a ``Sequential`` so checkpoint keys
    (``fc.linear.weight``) do not depend on the dropout setting.

    Grad-CAM targets ``layer4`` (or ``layer3``), whose spatial size is ``input / 32``
    (``input / 16``): ``2x2`` (``4x4``) at native ``64x64``, ``7x7`` (``14x14``) at ``224x224``.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(f"num_classes must be an int >= 2, got {num_classes!r}")
    if not isinstance(pretrained, bool):
        raise ValueError(f"pretrained must be a bool, got {pretrained!r}")
    if isinstance(dropout, bool) or not 0.0 <= float(dropout) < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

    model = resnet18(weights=IMAGENET_WEIGHTS if pretrained else None)
    model.fc = nn.Sequential(
        OrderedDict(
            dropout=nn.Dropout(p=float(dropout)),
            linear=nn.Linear(RESNET18_FEATURES, num_classes),
        )
    )
    return model

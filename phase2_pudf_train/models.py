"""
Phase 2 – Model definitions.

Factory function to build a target model (default: ResNet-18) with optional
pretrained initialisation and configurable number of output classes.
"""

import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_ARCHS = [
    "resnet18", "resnet50", "resnet101",
    "vgg16", "mobilenet_v2", "efficientnet_b0",
]


def build_model(arch: str = "resnet18",
                pretrained: bool = False,
                num_classes: int = 1000) -> nn.Module:
    """
    Build a classification model.

    Args:
        arch:        Architecture name (see SUPPORTED_ARCHS).
        pretrained:  If True, start from IMAGENET1K_V1 weights.
        num_classes: Number of output classes (1000 for full ImageNet).

    Returns:
        nn.Module ready for training.
    """
    weights = "IMAGENET1K_V1" if pretrained else None

    arch_lower = arch.lower()

    if arch_lower == "resnet18":
        model = models.resnet18(weights=weights)
    elif arch_lower == "resnet50":
        model = models.resnet50(weights=weights)
    elif arch_lower == "resnet101":
        model = models.resnet101(weights=weights)
    elif arch_lower == "vgg16":
        model = models.vgg16(weights=weights)
    elif arch_lower == "mobilenet_v2":
        model = models.mobilenet_v2(weights=weights)
    elif arch_lower == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. "
                         f"Choose from {SUPPORTED_ARCHS}")

    # Adjust final layer if num_classes != 1000
    if num_classes != 1000:
        if hasattr(model, "fc"):
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif hasattr(model, "classifier"):
            if isinstance(model.classifier, nn.Sequential):
                last = model.classifier[-1]
                model.classifier[-1] = nn.Linear(last.in_features, num_classes)
            else:
                model.classifier = nn.Linear(
                    model.classifier.in_features, num_classes
                )

    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

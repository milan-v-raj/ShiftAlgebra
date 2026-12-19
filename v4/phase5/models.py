"""Scratch-initialized CIFAR-100 model bank for the Phase-5 confirmation."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

FAMILIES = (
    "resnet18_cifar",
    "wide_resnet28_4",
    "densenet121_cifar",
    "mobilenet_v3_large_cifar",
    "efficientnet_b0_cifar",
    "convnext_tiny_cifar",
)
RECIPES = ("erm_flip", "label_smooth", "noise_aug")
EPOCHS = 20

MODEL_SPECS = {
    "resnet18_cifar": {
        "display_name": "ResNet-18",
        "source": "torchvision.models.resnet18(weights=None)",
        "cifar_adaptation": "3x3 stem, stride 1, max-pool removed, 100-class head",
    },
    "wide_resnet28_4": {
        "display_name": "WideResNet-28-4",
        "source": "local CIFAR WideResNet implementation",
        "cifar_adaptation": "depth 28, widen factor 4, 100-class head",
    },
    "densenet121_cifar": {
        "display_name": "DenseNet-121",
        "source": "torchvision.models.densenet121(weights=None)",
        "cifar_adaptation": "3x3 stride-2 stem, no max-pool, 100-class head; bottleneck activation checkpointing enabled",
    },
    "mobilenet_v3_large_cifar": {
        "display_name": "MobileNetV3-Large",
        "source": "torchvision.models.mobilenet_v3_large(weights=None)",
        "cifar_adaptation": "stem stride 1, 100-class head",
    },
    "efficientnet_b0_cifar": {
        "display_name": "EfficientNet-B0",
        "source": "torchvision.models.efficientnet_b0(weights=None)",
        "cifar_adaptation": "stem stride 1, 100-class head",
    },
    "convnext_tiny_cifar": {
        "display_name": "ConvNeXt-Tiny",
        "source": "torchvision.models.convnext_tiny(weights=None)",
        "cifar_adaptation": "native 4x4/stride-4 stem retained for 32x32 input, 100-class head",
    },
}


class ResNet18CIFAR(nn.Module):
    def __init__(self, classes: int = 100):
        super().__init__()
        backbone = tv_models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        backbone.maxpool = nn.Identity()
        features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Linear(features, classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class WideBasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, dropout: float):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(p=dropout) if dropout else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
        )
        self.preactivate_shortcut = in_channels != out_channels or stride != 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        activated = F.relu(self.bn1(x), inplace=False)
        residual = self.shortcut(activated if self.preactivate_shortcut else x)
        z = self.conv1(activated)
        z = self.conv2(self.dropout(F.relu(self.bn2(z), inplace=False)))
        return residual + z


class WideResNet28x4(nn.Module):
    def __init__(self, classes: int = 100, dropout: float = 0.0):
        super().__init__()
        blocks_per_stage = (28 - 4) // 6
        channels = (16, 16 * 4, 32 * 4, 64 * 4)
        self.stem = nn.Conv2d(3, channels[0], 3, 1, 1, bias=False)
        stages = []
        in_channels = channels[0]
        for stage, out_channels in enumerate(channels[1:]):
            stride = 1 if stage == 0 else 2
            blocks = [WideBasicBlock(in_channels, out_channels, stride, dropout)]
            blocks.extend(
                WideBasicBlock(out_channels, out_channels, 1, dropout)
                for _ in range(blocks_per_stage - 1)
            )
            stages.append(nn.Sequential(*blocks))
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.final_norm = nn.BatchNorm2d(channels[-1])
        self.head = nn.Linear(channels[-1], classes)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stages(self.stem(x))
        z = F.relu(self.final_norm(z), inplace=False)
        return F.adaptive_avg_pool2d(z, output_size=1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class DenseNet121CIFAR(nn.Module):
    def __init__(self, classes: int = 100):
        super().__init__()
        backbone = tv_models.densenet121(weights=None)
        backbone.features.conv0 = nn.Conv2d(3, 64, 3, 2, 1, bias=False)
        backbone.features.pool0 = nn.Identity()
        for module in backbone.features.modules():
            if hasattr(module, "memory_efficient"):
                module.memory_efficient = True
        features = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.head = nn.Linear(features, classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.backbone.features(x), inplace=False)
        return F.adaptive_avg_pool2d(z, output_size=1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class MobileNetV3LargeCIFAR(nn.Module):
    def __init__(self, classes: int = 100):
        super().__init__()
        backbone = tv_models.mobilenet_v3_large(weights=None)
        backbone.features[0][0].stride = (1, 1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        classifier = list(backbone.classifier.children())
        self.projection = nn.Sequential(*classifier[:-1])
        self.head = nn.Linear(classifier[-1].in_features, classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.avgpool(self.features(x)).flatten(1)
        return self.projection(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class EfficientNetB0CIFAR(nn.Module):
    def __init__(self, classes: int = 100):
        super().__init__()
        backbone = tv_models.efficientnet_b0(weights=None)
        backbone.features[0][0].stride = (1, 1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.dropout = backbone.classifier[0]
        self.head = nn.Linear(backbone.classifier[1].in_features, classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.avgpool(self.features(x)).flatten(1)
        return self.dropout(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class ConvNeXtTinyCIFAR(nn.Module):
    def __init__(self, classes: int = 100):
        super().__init__()
        backbone = tv_models.convnext_tiny(weights=None)
        self.features = backbone.features
        self.norm = backbone.classifier[0]
        self.flatten = backbone.classifier[1]
        self.head = nn.Linear(backbone.classifier[2].in_features, classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.norm(self.features(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def make_model(family: str, classes: int = 100) -> nn.Module:
    constructors = {
        "resnet18_cifar": ResNet18CIFAR,
        "wide_resnet28_4": WideResNet28x4,
        "densenet121_cifar": DenseNet121CIFAR,
        "mobilenet_v3_large_cifar": MobileNetV3LargeCIFAR,
        "efficientnet_b0_cifar": EfficientNetB0CIFAR,
        "convnext_tiny_cifar": ConvNeXtTinyCIFAR,
    }
    try:
        return constructors[family](classes=classes)
    except KeyError as error:
        raise ValueError(f"unknown Phase-5 architecture family: {family}") from error


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

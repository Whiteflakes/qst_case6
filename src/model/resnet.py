"""ResNet-based regressor for beam-splitter parameters."""

from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn
from torchvision import models


class ResNetRegressor(nn.Module):
    """ResNet backbone with global pooling and dense head."""

    def __init__(
        self,
        input_channels: int,
        resnet_depth: int,
        pretrained: bool,
        freeze_backbone: bool,
        trainable_blocks: int,
        fc_units: Iterable[int],
        output_dim: int,
        dropout: float,
        output_activation: str = "sigmoid",
    ) -> None:
        super().__init__()

        backbone = _build_backbone(resnet_depth, pretrained)

        if input_channels != 3:
            backbone.conv1 = nn.Conv2d(
                input_channels,
                backbone.conv1.out_channels,
                kernel_size=backbone.conv1.kernel_size,
                stride=backbone.conv1.stride,
                padding=backbone.conv1.padding,
                bias=False,
            )

        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if freeze_backbone:
            _freeze_backbone(self.backbone, trainable_blocks)
        head_layers: List[nn.Module] = []
        for units in fc_units:
            head_layers.extend(
                [nn.Linear(in_features, units), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            )
            in_features = units

        head_layers.append(nn.Linear(in_features, output_dim))
        self.head = nn.Sequential(*head_layers)

        if output_activation == "sigmoid":
            self.output_activation = nn.Sigmoid()
        elif output_activation == "tanh":
            self.output_activation = nn.Tanh()
        elif output_activation in {"none", "linear", "identity"}:
            self.output_activation = nn.Identity()
        else:
            raise ValueError(f"Unknown output activation: {output_activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        outputs = self.head(features)
        return self.output_activation(outputs)


def _build_backbone(depth: int, pretrained: bool) -> nn.Module:
    if depth == 18:
        return models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    if depth == 34:
        return models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
    if depth == 50:
        return models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
    raise ValueError(f"Unsupported ResNet depth: {depth}")


def _freeze_backbone(backbone: nn.Module, trainable_blocks: int) -> None:
    """Freeze all backbone params, then unfreeze the last N blocks."""
    for param in backbone.parameters():
        param.requires_grad = False

    if trainable_blocks <= 0:
        return

    block_order = ["layer4", "layer3", "layer2", "layer1"]
    for block_name in block_order[:trainable_blocks]:
        block = getattr(backbone, block_name, None)
        if block is None:
            continue
        for param in block.parameters():
            param.requires_grad = True

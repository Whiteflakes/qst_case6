"""Model factory helpers."""

from typing import Dict

from torch import nn

from src.model.resnet import ResNetRegressor


def build_model(config: Dict) -> nn.Module:
    """Instantiate a model from configuration."""
    model_cfg = config["model"]
    num_bs = len(config["circuit"]["beam_splitters"]["modes"])
    encoding = config["model"].get("target_encoding", "raw")
    output_dim = num_bs * 2 if encoding == "raw" else num_bs * 3

    if model_cfg["type"] == "resnet":
        return ResNetRegressor(
            input_channels=model_cfg["input_channels"],
            resnet_depth=model_cfg["resnet_depth"],
            pretrained=model_cfg["pretrained"],
            freeze_backbone=model_cfg.get("freeze_backbone", False),
            trainable_blocks=model_cfg.get("trainable_blocks", 1),
            fc_units=model_cfg["fc_units"],
            output_dim=output_dim,
            dropout=model_cfg["dropout"],
            output_activation=model_cfg["output_activation"],
        )

    raise ValueError(f"Unknown model type: {model_cfg['type']}")

"""Evaluation entrypoint for the beam-splitter CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import sys
import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.data.dataset import WignerBSDataset
from src.model.factory import build_model
from src.model.utils import decode_bs_params
from src.utils.config import load_config


def evaluate(config: Dict, split: str = "test") -> None:
    """Evaluate the trained model on a dataset split."""
    device_cfg = config["training"]["device"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_cfg == "auto" else torch.device(device_cfg)

    dataset = WignerBSDataset(config, split=split)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False)

    model = build_model(config).to(device)
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path(config["paths"]["root"]) / checkpoint_dir
    checkpoint_path = checkpoint_dir / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    criterion = nn.MSELoss(reduction="sum")
    total_loss = 0.0
    total_samples = 0
    theta_abs_err = 0.0
    phi_abs_err = 0.0
    num_bs = len(config["circuit"]["beam_splitters"]["modes"])

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, targets).item()
            total_samples += images.size(0)

            pred_decoded = decode_bs_params(outputs.detach().cpu().numpy(), config)
            target_decoded = decode_bs_params(targets.detach().cpu().numpy(), config)

            pred_theta = pred_decoded[:, :num_bs]
            pred_phi = pred_decoded[:, num_bs:]
            target_theta = target_decoded[:, :num_bs]
            target_phi = target_decoded[:, num_bs:]

            theta_abs_err += np.abs(pred_theta - target_theta).sum()
            phi_delta = np.abs(
                (pred_phi - target_phi + np.pi) % (2 * np.pi) - np.pi
            )
            phi_abs_err += phi_delta.sum()

    mse = total_loss / max(total_samples, 1)
    denom = max(total_samples * num_bs, 1)
    theta_mae = theta_abs_err / denom
    phi_mae = phi_abs_err / denom

    print(f"{split} MSE (normalized): {mse:.6f}")
    print(f"{split} Theta MAE (rad): {theta_mae:.6f}")
    print(f"{split} Phi MAE (rad): {phi_mae:.6f}")

    dataset.close()


def main() -> None:
    """CLI entrypoint."""
    circuit_path = root / "config" / "circuit.yaml"
    model_path = root / "config" / "model.yaml"

    _, _, merged = load_config(circuit_path, model_path)
    evaluate(merged, split="test")


if __name__ == "__main__":
    main()

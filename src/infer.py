"""Inference entrypoint for predicting beam-splitter parameters."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.data.dataset import WignerBSDataset
from src.model.factory import build_model
from src.model.utils import decode_bs_params
from src.utils.config import load_config


def main(sample_index: int = 0) -> None:
    """Run inference on a single dataset sample."""
    circuit_path = root / "config" / "circuit.yaml"
    model_path = root / "config" / "model.yaml"

    _, _, merged = load_config(circuit_path, model_path)

    device_cfg = merged["training"]["device"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_cfg == "auto" else torch.device(device_cfg)

    dataset = WignerBSDataset(merged, split="test")
    image, target = dataset[sample_index]

    model = build_model(merged).to(device)
    checkpoint_dir = Path(merged["training"]["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path(merged["paths"]["root"]) / checkpoint_dir
    checkpoint_path = checkpoint_dir / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with torch.no_grad():
        pred = model(image.unsqueeze(0).to(device)).cpu().numpy().squeeze(0)

    pred_decoded = decode_bs_params(pred, merged)
    target_decoded = decode_bs_params(target.numpy(), merged)

    print("Predicted (theta..., phi...):", pred_decoded)
    print("Target    (theta..., phi...):", target_decoded)

    dataset.close()


if __name__ == "__main__":
    main()

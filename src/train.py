"""Training entrypoint for the beam-splitter CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.data.dataset import WignerBSDataset
from src.model.factory import build_model
from src.utils.config import load_config
from src.utils.seed import set_seed


def _resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    config: Dict,
) -> Tuple[float, float]:
    """Run a single train or eval epoch."""
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        if is_train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = _angle_aware_loss(outputs, targets, config)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss encountered. Check dataset generation.")

        if is_train:
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, total_samples


def _angle_aware_loss(pred: torch.Tensor, target: torch.Tensor, config: Dict) -> torch.Tensor:
    """Angle-aware loss combining MSE/MAE for theta and circular phi distance."""
    encoding = config["model"].get("target_encoding", "raw")
    num_bs = len(config["circuit"]["beam_splitters"]["modes"])
    weights = config["training"].get("loss_weights", {})

    w_theta_mse = float(weights.get("theta_mse", 1.0))
    w_theta_mae = float(weights.get("theta_mae", 0.0))
    w_phi_mse = float(weights.get("phi_mse", 1.0))
    w_phi_mae = float(weights.get("phi_mae", 0.0))

    if encoding == "phi_sincos":
        theta_pred = pred[:, :num_bs]
        sin_pred = pred[:, num_bs : 2 * num_bs]
        cos_pred = pred[:, 2 * num_bs : 3 * num_bs]

        theta_true = target[:, :num_bs]
        sin_true = target[:, num_bs : 2 * num_bs]
        cos_true = target[:, 2 * num_bs : 3 * num_bs]

        theta_mse = F.mse_loss(theta_pred, theta_true)
        theta_mae = F.l1_loss(theta_pred, theta_true)

        sin_pred = sin_pred * 2.0 - 1.0
        cos_pred = cos_pred * 2.0 - 1.0
        sin_true = sin_true * 2.0 - 1.0
        cos_true = cos_true * 2.0 - 1.0

        norm_pred = torch.sqrt(sin_pred**2 + cos_pred**2 + 1e-8)
        norm_true = torch.sqrt(sin_true**2 + cos_true**2 + 1e-8)
        sin_pred = sin_pred / norm_pred
        cos_pred = cos_pred / norm_pred
        sin_true = sin_true / norm_true
        cos_true = cos_true / norm_true

        sin_delta = sin_pred * cos_true - cos_pred * sin_true
        cos_delta = cos_pred * cos_true + sin_pred * sin_true
        delta = torch.atan2(sin_delta, cos_delta)

        phi_mse = torch.mean(delta**2)
        phi_mae = torch.mean(torch.abs(delta))

        return (
            w_theta_mse * theta_mse
            + w_theta_mae * theta_mae
            + w_phi_mse * phi_mse
            + w_phi_mae * phi_mae
        )

    theta_mse = F.mse_loss(pred, target)
    theta_mae = F.l1_loss(pred, target)
    return w_theta_mse * theta_mse + w_theta_mae * theta_mae


def train(config: Dict) -> None:
    """Train the model using the provided configuration."""
    training_cfg = config["training"]
    set_seed(training_cfg.get("seed"))

    device = _resolve_device(training_cfg["device"])

    train_dataset = WignerBSDataset(config, split="train")
    val_dataset = WignerBSDataset(config, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=True,
        num_workers=training_cfg["num_workers"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=False,
        num_workers=training_cfg["num_workers"],
    )

    model = build_model(config).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )
    root = Path(config["paths"]["root"])

    log_dir = Path(training_cfg["log_dir"])
    if not log_dir.is_absolute():
        log_dir = root / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    checkpoint_dir = Path(training_cfg["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = root / checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    log_every = max(1, int(training_cfg.get("log_every", 1)))
    checkpoint_every = int(training_cfg.get("checkpoint_every", 0) or 0)
    start_time = time.time()
    for epoch in range(1, training_cfg["epochs"] + 1):
        train_loss, _ = _run_epoch(model, train_loader, optimizer, device, config)
        val_loss, _ = _run_epoch(model, val_loader, None, device, config)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), checkpoint_dir / "best_model.pt")

        if checkpoint_every > 0 and epoch % checkpoint_every == 0:
            torch.save(model.state_dict(), checkpoint_dir / f"model_epoch_{epoch}.pt")

        if epoch % log_every == 0:
            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch:03d}/{training_cfg['epochs']} | "
                f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                f"elapsed={elapsed:.1f}s"
            )

    torch.save(model.state_dict(), checkpoint_dir / "last_model.pt")

    train_dataset.close()
    val_dataset.close()
    writer.close()


def main() -> None:
    """CLI entrypoint."""
    circuit_path = root / "config" / "circuit.yaml"
    model_path = root / "config" / "model.yaml"

    _, _, merged = load_config(circuit_path, model_path)
    train(merged)


if __name__ == "__main__":
    main()

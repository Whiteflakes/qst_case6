"""Dataset utilities for Wigner images and beam-splitter targets."""

from pathlib import Path
from typing import Any, Dict, Tuple, cast

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src.circuit.generator import CircuitGenerator, WignerFunctionGenerator


def _get_bs_bounds(config: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Construct min/max bounds for beam-splitter parameters."""
    bs_config = config["circuit"]["beam_splitters"]
    theta_min, theta_max = bs_config["theta_range"]
    phi_min, phi_max = bs_config["phi_range"]
    num_bs = len(bs_config["modes"])

    mins = np.array([theta_min] * num_bs + [phi_min] * num_bs, dtype=np.float32)
    maxs = np.array([theta_max] * num_bs + [phi_max] * num_bs, dtype=np.float32)
    return mins, maxs


def _encode_targets(params: Dict, config: Dict) -> np.ndarray:
    """Encode beam-splitter parameters into training targets."""
    bs_config = config["circuit"]["beam_splitters"]
    theta_min, theta_max = bs_config["theta_range"]

    theta = params["beam_splitters"]["theta"].astype(np.float32)
    phi = params["beam_splitters"]["phi"].astype(np.float32)

    encoding = config["model"].get("target_encoding", "raw")
    if encoding == "raw":
        order = config["model"].get("output_order", ["theta", "phi"])
        if order == ["theta", "phi"]:
            return np.concatenate([theta, phi], axis=0)
        if order == ["phi", "theta"]:
            return np.concatenate([phi, theta], axis=0)
        raise ValueError(f"Unsupported output order: {order}")

    if encoding == "phi_sincos":
        theta_norm = (theta - theta_min) / (theta_max - theta_min)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        sin_norm = (sin_phi + 1.0) / 2.0
        cos_norm = (cos_phi + 1.0) / 2.0
        return np.concatenate([theta_norm, sin_norm, cos_norm], axis=0)

    raise ValueError(f"Unknown target encoding: {encoding}")


def _normalize_minmax(values: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Min-max normalize values to [0, 1]."""
    return (values - mins) / (maxs - mins)


def _normalize_wigner(wigner: np.ndarray, config: Dict) -> np.ndarray:
    """Normalize Wigner values according to configuration."""
    strategy = config["data"]["normalize"]["wigner"]
    if strategy == "none":
        return wigner
    if strategy == "minmax":
        vmin = config["wigner"]["vmin"]
        vmax = config["wigner"]["vmax"]
        wigner = np.clip(wigner, vmin, vmax)
        return (wigner - vmin) / (vmax - vmin)
    raise ValueError(f"Unknown Wigner normalization strategy: {strategy}")


def generate_dataset(config: Dict, output_path: str | Path) -> None:
    """Generate and persist a dataset of Wigner images and BS parameters."""
    output_path = Path(output_path)
    if not output_path.is_absolute() and "paths" in config:
        output_path = Path(config["paths"]["root"]) / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_samples = config["data"]["num_samples"]
    resolution = config["wigner"]["resolution"]
    num_bs = len(config["circuit"]["beam_splitters"]["modes"])
    encoding = config["model"].get("target_encoding", "raw")
    target_dim = num_bs * 2 if encoding == "raw" else num_bs * 3

    images = np.zeros((num_samples, resolution, resolution, 1), dtype=np.float32)
    targets = np.zeros((num_samples, target_dim), dtype=np.float32)

    circuit_generator = CircuitGenerator(config)
    wigner_generator = WignerFunctionGenerator(config)

    log_every = int(config["data"].get("log_every", 0) or 0)
    max_attempts = int(config["data"].get("max_attempts", 5) or 5)
    if log_every > 0:
        print(f"Generating {num_samples} samples...")

    for idx in range(num_samples):
        for attempt in range(1, max_attempts + 1):
            params = circuit_generator.generate_params()
            state, _ = circuit_generator.generate_circuit(params)
            wigner, extent = wigner_generator.generate_wigner_function(state)
            image = wigner_generator.generate_wigner_image(wigner, extent)
            image = _normalize_wigner(image, config)

            if np.isfinite(image).all():
                images[idx] = image

                targets[idx] = _encode_targets(params, config)
                break

            if attempt == max_attempts:
                raise RuntimeError(
                    "Failed to generate a finite Wigner sample after "
                    f"{max_attempts} attempts. Consider reducing max_photons, "
                    "tightening squeezing, or increasing cutoffs."
                )

        if log_every > 0 and (idx + 1) % log_every == 0:
            print(f"Generated {idx + 1}/{num_samples} samples")

    with h5py.File(output_path, "w") as handle:
        handle.create_dataset("wigner", data=images, compression="gzip")
        handle.create_dataset("targets", data=targets, compression="gzip")

    if log_every > 0:
        print(f"Saved dataset to {output_path}")


class WignerBSDataset(Dataset):
    """Torch dataset for Wigner images and beam-splitter targets."""

    def __init__(self, config: Dict, split: str = "train"):
        """Initialize the dataset.

        Args:
            config: Merged configuration dictionary.
            split: One of ``train``, ``val``, or ``test``.
        """
        self.config = config
        self.split = split

        dataset_path = Path(config["data"]["dataset_path"])
        if not dataset_path.is_absolute():
            dataset_path = Path(config["paths"]["root"]) / dataset_path
        if config["data"]["regenerate"] or not dataset_path.exists():
            generate_dataset(config, dataset_path)

        self._h5 = h5py.File(dataset_path, "r")
        self._wigner: Any
        self._targets: Any
        if config["data"]["cache_in_memory"]:
            wigner_ds = cast(h5py.Dataset, self._h5["wigner"])
            target_ds = cast(h5py.Dataset, self._h5["targets"])
            self._wigner = wigner_ds[...]
            self._targets = target_ds[...]
            self._h5.close()
            self._h5 = None
        else:
            self._wigner = cast(h5py.Dataset, self._h5["wigner"])
            self._targets = cast(h5py.Dataset, self._h5["targets"])

        total = len(self._wigner)
        train_ratio, val_ratio, test_ratio = config["data"]["split"]
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        if split == "train":
            self._indices = np.arange(0, train_end)
        elif split == "val":
            self._indices = np.arange(train_end, val_end)
        elif split == "test":
            self._indices = np.arange(val_end, total)
        else:
            raise ValueError(f"Unknown split: {split}")

        self._target_encoding = config["model"].get("target_encoding", "raw")
        self._target_mins, self._target_maxs = _get_bs_bounds(config)
        self._target_strategy = config["data"]["normalize"]["targets"]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = self._indices[idx]
        image = self._wigner[real_idx]
        target = self._targets[real_idx]

        if self._target_encoding == "raw":
            if self._target_strategy == "minmax":
                target = _normalize_minmax(target, self._target_mins, self._target_maxs)
            elif self._target_strategy != "none":
                raise ValueError(
                    f"Unknown target normalization strategy: {self._target_strategy}"
                )
        elif self._target_strategy not in {"none", "raw"}:
            raise ValueError(
                "Target normalization is not supported for encoding "
                f"{self._target_encoding}."
            )

        image = torch.from_numpy(image).permute(2, 0, 1)
        target = torch.from_numpy(target)
        return image.float(), target.float()

    def close(self) -> None:
        """Close the underlying HDF5 file handle."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

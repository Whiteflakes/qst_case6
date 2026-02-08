"""Utilities for decoding model outputs."""

from __future__ import annotations  # Not necessary but hehe

from typing import Dict

import numpy as np


def _get_bs_bounds(config: Dict) -> tuple[np.ndarray, np.ndarray]:
    bs_config = config["circuit"]["beam_splitters"]
    theta_min, theta_max = bs_config["theta_range"]
    phi_min, phi_max = bs_config["phi_range"]
    num_bs = len(bs_config["modes"])

    mins = np.array([theta_min] * num_bs + [phi_min] * num_bs, dtype=np.float32)
    maxs = np.array([theta_max] * num_bs + [phi_max] * num_bs, dtype=np.float32)
    return mins, maxs


def decode_bs_params(encoded: np.ndarray, config: Dict) -> np.ndarray:
    """Convert encoded outputs back to physical beam-splitter parameters."""
    encoding = config["model"].get("target_encoding", "raw")
    mins, maxs = _get_bs_bounds(config)
    num_bs = len(config["circuit"]["beam_splitters"]["modes"])

    values = np.asarray(encoded)
    is_vector = values.ndim == 1
    if is_vector:
        values = values[None, :]

    if encoding == "raw":
        decoded = values * (maxs - mins) + mins
    elif encoding == "phi_sincos":
        theta_min = mins[:num_bs]
        theta_max = maxs[:num_bs]

        theta_norm = values[:, :num_bs]
        sin_norm = values[:, num_bs : 2 * num_bs]
        cos_norm = values[:, 2 * num_bs : 3 * num_bs]

        theta = theta_min + theta_norm * (theta_max - theta_min)
        sin_phi = sin_norm * 2.0 - 1.0
        cos_phi = cos_norm * 2.0 - 1.0

        norm = np.sqrt(sin_phi**2 + cos_phi**2) + 1e-8
        sin_phi = sin_phi / norm
        cos_phi = cos_phi / norm
        phi = np.mod(np.arctan2(sin_phi, cos_phi), 2 * np.pi)

        decoded = np.concatenate([theta, phi], axis=1)
    else:
        raise ValueError(f"Unknown target encoding: {encoding}")

    return decoded[0] if is_vector else decoded

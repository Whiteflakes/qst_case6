"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import yaml


def load_yaml(path: str | Path) -> Dict:
    """Load a YAML file into a dictionary.

    Args:
        path: Path to a YAML file.

    Returns:
        Parsed YAML content as a dictionary.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_config(
    circuit_path: str | Path,
    model_path: str | Path,
) -> Tuple[Dict, Dict, Dict]:
    """Load circuit and model configuration files.

    Args:
        circuit_path: Path to ``circuit.yaml``.
        model_path: Path to ``model.yaml``.

    Returns:
        Tuple of (circuit_config, model_config, merged_config).
    """
    circuit_config = load_yaml(circuit_path)
    model_config = load_yaml(model_path)

    merged = {}
    merged.update(circuit_config)
    merged.update(model_config)

    root = Path(circuit_path).resolve().parents[1]
    merged["paths"] = {"root": root}

    return circuit_config, model_config, merged

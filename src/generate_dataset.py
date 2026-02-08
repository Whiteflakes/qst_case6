"""CLI entrypoint to generate the Wigner dataset."""

from __future__ import annotations

from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.data.dataset import generate_dataset
from src.utils.config import load_config


def main() -> None:
    circuit_path = root / "config" / "circuit.yaml"
    model_path = root / "config" / "model.yaml"

    _, _, merged = load_config(circuit_path, model_path)
    dataset_path = merged["data"]["dataset_path"]
    generate_dataset(merged, dataset_path)


if __name__ == "__main__":
    main()

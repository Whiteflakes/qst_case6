"""Visualize part of the dataset in data/wigner_bs_dataset.h5."""

from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.model.utils import decode_bs_params
from src.utils.config import load_config

def main() -> None:
    circuit_path = root / "config" / "circuit.yaml"
    model_path = root / "config" / "model.yaml"
    _, _, config = load_config(circuit_path, model_path)

    dataset_path = root / "data" / "wigner_bs_dataset.h5"
    with h5py.File(dataset_path, "r") as h5:
        wigner_ds = h5["wigner"]
        target_ds = h5["targets"]

        for i in range(3):
            wigner = wigner_ds[i].squeeze(-1)
            target = target_ds[i]

            if config["data"]["normalize"]["wigner"] == "minmax":
                vmin = config["wigner"]["vmin"]
                vmax = config["wigner"]["vmax"]
                wigner = wigner * (vmax - vmin) + vmin
            else:
                vmin = config["wigner"]["vmin"]
                vmax = config["wigner"]["vmax"]

            decoded = decode_bs_params(target, config)
            print(f"Sample {i}: Target (theta..., phi...): {decoded}")
            plt.imshow(wigner, cmap="RdBu", vmin=vmin, vmax=vmax)
            plt.colorbar()
            plt.title(f"Sample {i} Wigner Function")
            plt.show()

if __name__ == "__main__":
    main()  
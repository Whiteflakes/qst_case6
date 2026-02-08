"""Circuit and Wigner-function data generation utilities."""

from functools import reduce
from typing import Dict, Tuple

import numpy as np
from mrmustard.lab import Circuit, Number, SqueezedVacuum
from mrmustard.lab.transformations import BSgate
from mrmustard.physics.wigner import wigner_discretized


class CircuitGenerator:
    """Generate random circuit parameters and contracted states."""

    def __init__(self, config: Dict):
        """Initialize the generator.

        Args:
            config: Configuration dictionary containing circuit settings.
        """
        self.config = config

    def generate_params(self) -> Dict:
        """Sample random circuit parameters within configured bounds."""
        params: Dict = {}

        max_squeezing = self.config["circuit"]["max_squeezing"]
        modes = self.config["circuit"]["modes"]
        squeezing_params = np.random.uniform(-max_squeezing, max_squeezing, modes)
        params["squeezing"] = squeezing_params

        bs_config = self.config["circuit"]["beam_splitters"]
        theta_min, theta_max = bs_config["theta_range"]
        phi_min, phi_max = bs_config["phi_range"]
        bs_modes = bs_config["modes"]

        theta = np.random.uniform(theta_min, theta_max, len(bs_modes))
        phi = np.random.uniform(phi_min, phi_max, len(bs_modes))

        params["beam_splitters"] = {"modes": bs_modes, "theta": theta, "phi": phi}

        photon_numbers = np.random.randint(0, self.config["circuit"]["max_photons"] + 1, modes - 1)
        params["photon_numbers"] = photon_numbers

        return params
    
    def generate_circuit(self, params: Dict):
        """Build and contract a circuit from sampled parameters.

        Args:
            params: Parameter dictionary produced by ``generate_params``.

        Returns:
            Tuple of (output_state, params).
        """
        input_state = [
            SqueezedVacuum(i, r, phi=(0 if i % 2 == 1 else np.pi / 2))
            for i, r in enumerate(params["squeezing"])
        ]

        bs_params = params["beam_splitters"]
        BSgates = [
            BSgate(mode, theta, phi)
            for mode, theta, phi in zip(bs_params["modes"], bs_params["theta"], bs_params["phi"])
        ]

        interferometer = reduce(lambda x, y: x >> y, BSgates)

        measurement = [
            Number(mode=i, n=n).dual for i, n in enumerate(params["photon_numbers"])
        ]

        circuit = Circuit(input_state) >> interferometer >> Circuit(measurement)
        out = circuit.contract()
        normalize = getattr(out, "normalize", None)
        if callable(normalize):
            out = normalize()

        return out, params

        
class WignerFunctionGenerator:
    """Generate discretized Wigner functions and images."""

    def __init__(self, config: Dict):
        """Initialize the generator.

        Args:
            config: Configuration dictionary containing Wigner settings.
        """
        self.config = config

    def generate_wigner_function(
        self, state
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[float, float, float, float]]:
        """Compute the discretized Wigner function for a state."""
        x_min, x_max = self.config["wigner"]["x_range"]
        p_min, p_max = self.config["wigner"]["p_range"]
        resolution = self.config["wigner"]["resolution"]

        x = np.linspace(x_min, x_max, resolution)
        p = np.linspace(p_min, p_max, resolution)

        rho = state.dm().ansatz.array
        wigner = wigner_discretized(rho, x, p)

        return wigner, (x_min, x_max, p_min, p_max)


    def generate_wigner_image(self, wigner, extent) -> np.ndarray:
        """Convert a Wigner function grid into a single-channel image array."""
        wig, _, _ = wigner
        wig = wig.T  # Transpose to match the orientation of the image

        wig = np.expand_dims(wig, axis=-1)  # Add a channel dimension for grayscale
        return wig.astype(np.float32)
"""Seed helper for deterministic runs."""

from __future__ import annotations

import random
from typing import Optional

import numpy as np


try:  # torch is optional for non-training workflows
    import torch
except ImportError:  # pragma: no cover - torch may be unavailable in some environments
    torch = None


def set_seed(seed: Optional[int]) -> None:
    """Seed Python, NumPy, and Torch random generators.

    Args:
        seed: Seed value. If ``None``, no action is taken.
    """
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

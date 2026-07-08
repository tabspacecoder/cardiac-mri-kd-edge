"""Global reproducibility utilities."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_global_seeds(seed: int) -> None:
    """Set seeds for Python random, NumPy, and PyTorch for full reproducibility.

    Also enables cuDNN deterministic mode (may reduce throughput slightly).

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

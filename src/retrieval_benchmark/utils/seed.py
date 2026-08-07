"""Global seeding for reproducibility."""

from __future__ import annotations

import os
import random

import numpy as np

from retrieval_benchmark.utils.logging import get_logger

logger = get_logger(__name__)


def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and (if available) PyTorch for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed. The same seed should produce identical subsamples,
        random projections, and (where deterministic algorithms allow)
        model behaviour.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # Deterministic algorithms can hurt performance; enable only when
            # strict reproducibility is required.
            # torch.use_deterministic_algorithms(True)
    except ImportError:
        pass

    logger.debug("Global seed set", seed=seed)

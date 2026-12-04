"""Deterministic random seeding and multi-backend RNG state snapshot/restore."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

# Allow lightweight environments without PyTorch to use Python/NumPy seeding helpers.
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def set_seed(seed: int) -> None:
    """Lock Python, NumPy, and PyTorch (CPU + CUDA) random generators to one seed."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng_state() -> dict[str, Any]:
    """Snapshot Python, NumPy, PyTorch CPU, and CUDA RNG states for checkpoint resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": None,
        "cuda": None,
    }
    if torch is not None:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any] | None) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states from a checkpoint snapshot."""
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if torch is not None:
        if state.get("torch") is not None:
            torch.set_rng_state(state["torch"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])


__all__ = ["get_rng_state", "set_rng_state", "set_seed"]

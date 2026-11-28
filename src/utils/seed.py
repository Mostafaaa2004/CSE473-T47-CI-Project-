# Small module: lock random seeds and snapshot/restore all RNG states for resuming.

import random

import numpy as np

# PyTorch is always available in Colab; allow graceful import on laptops without torch.
try:
    import torch
except ImportError:
    torch = None


def set_seed(seed):
    """Lock Python, NumPy, and PyTorch (CPU + GPU) random generators to one seed."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            # Seed every available GPU (Colab usually gives 1 GPU).
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        # Ask cuDNN for deterministic convolution math instead of fastest-by-luck.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng_state():
    """Snapshot all 4 RNG states so last.pt can restore them after a crash/disconnect."""
    state = {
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


def set_rng_state(state):
    """Restore all 4 RNG states from a checkpoint snapshot."""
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

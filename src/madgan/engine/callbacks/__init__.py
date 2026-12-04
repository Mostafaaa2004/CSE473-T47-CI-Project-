"""Composable training lifecycle callbacks."""

from madgan.engine.callbacks.base import Callback
from madgan.engine.callbacks.checkpoint import CheckpointCallback, get_run_paths
from madgan.engine.callbacks.early_stopping import EarlyStoppingCallback
from madgan.engine.callbacks.kl_warmup import KLWarmupCallback
from madgan.engine.callbacks.progress import ProgressCallback
from madgan.engine.callbacks.run_record import RunRecordCallback
from madgan.engine.callbacks.viz import (
    LiveNotebookCallback,
    ReconGridArtifactCallback,
    TensorBoardCallback,
    save_loss_curves_png,
    stitch_recon_grid,
)

__all__ = [
    "Callback",
    "CheckpointCallback",
    "EarlyStoppingCallback",
    "KLWarmupCallback",
    "LiveNotebookCallback",
    "ProgressCallback",
    "ReconGridArtifactCallback",
    "RunRecordCallback",
    "TensorBoardCallback",
    "get_run_paths",
    "save_loss_curves_png",
    "stitch_recon_grid",
]

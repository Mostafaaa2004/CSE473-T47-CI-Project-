"""Training engine, optimizer/scheduler factories, and run telemetry."""

from src.engine.ae_trainer import (
    AETrainer,
    run_ae_from_config,
    run_ae_interrupt_resume_smoke_test,
    run_ae_sweep,
    summarize_ae_sweep,
)
from src.engine.base_trainer import BaseTrainer
from src.engine.cls_trainer import ClsTrainer
from src.engine.factories import build_optimizer, build_scheduler, measure_inference_time
from src.engine.live_viz import LiveAEPlotter, TensorBoardAELogger, compose_callbacks
from src.engine.tracker import RunTracker

__all__ = [
    "AETrainer",
    "BaseTrainer",
    "ClsTrainer",
    "LiveAEPlotter",
    "RunTracker",
    "TensorBoardAELogger",
    "build_optimizer",
    "build_scheduler",
    "compose_callbacks",
    "measure_inference_time",
    "run_ae_from_config",
    "run_ae_interrupt_resume_smoke_test",
    "run_ae_sweep",
    "summarize_ae_sweep",
]

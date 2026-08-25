"""Training utilities for JacobianODE: model creation, training, and logging."""

from __future__ import annotations

from .model_factory import make_model
from .trainer import build_test_result_payload, compute_verification_summary, train_model
from .logging import log_training_info, setup_wandb

__all__ = [
    "make_model",
    "train_model",
    "compute_verification_summary",
    "build_test_result_payload",
    "log_training_info",
    "setup_wandb",
]

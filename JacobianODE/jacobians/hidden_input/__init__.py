"""Exogenous hidden-input experiments for JacobianODE."""

from .data import (
    DEFAULT_FREQUENCIES,
    HiddenInputDataset,
    ObservedTrajectories,
    SealedGroundTruth,
    evaluate_fourier_numpy,
    generate_hidden_input_dataset,
)
from .dynamics import evaluate_fourier, line_integral, native_rollout
from .models import AdditiveInputJacobian, AutonomousJacobian

__all__ = [
    "DEFAULT_FREQUENCIES",
    "AdditiveInputJacobian",
    "AutonomousJacobian",
    "HiddenInputDataset",
    "ObservedTrajectories",
    "SealedGroundTruth",
    "evaluate_fourier",
    "evaluate_fourier_numpy",
    "generate_hidden_input_dataset",
    "line_integral",
    "native_rollout",
]

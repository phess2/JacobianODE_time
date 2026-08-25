"""Reusable diagnostics for the forced-Duffing failure explorer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


NOISE_LEVELS = (0.01, 0.05, 0.1)
RUN_NUMBERS = tuple(range(5))
CONDITION_NAMES = ("ordinary_heldout", "heldout_phase")
COMPONENT_INDICES = {"j21": (1, 0), "j22": (1, 1), "j23": (1, 2)}


def wrap_phase(value: float | np.ndarray) -> float | np.ndarray:
    """Wrap radians to the half-open interval ``[-pi, pi)``."""
    wrapped = (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if wrapped.ndim == 0 else wrapped


def coefficient_of_determination(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return R-squared, or NaN when the reference is constant."""
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    denominator = float(np.sum(np.square(truth - np.mean(truth))))
    if denominator == 0.0:
        return float("nan")
    return float(1.0 - np.sum(np.square(truth - prediction)) / denominator)


def fit_j21(q: np.ndarray, prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Fit the learned J21 response as an affine function of q squared."""
    q_squared = np.square(np.asarray(q, dtype=float).reshape(-1))
    predicted = np.asarray(prediction, dtype=float).reshape(-1)
    expected = np.asarray(truth, dtype=float).reshape(-1)
    design = np.column_stack((q_squared, np.ones_like(q_squared)))
    slope, intercept = np.linalg.lstsq(design, predicted, rcond=None)[0]
    fitted = design @ np.array([slope, intercept])
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "affine_fit_r2": coefficient_of_determination(predicted, fitted),
        "truth_r2": coefficient_of_determination(expected, predicted),
        "residual_rms": float(np.sqrt(np.mean(np.square(predicted - fitted)))),
        "rmse": float(np.sqrt(np.mean(np.square(predicted - expected)))),
    }


def fit_j22(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Summarize bias and variability around the constant J22 target."""
    predicted = np.asarray(prediction, dtype=float).reshape(-1)
    expected = np.asarray(truth, dtype=float).reshape(-1)
    return {
        "mean": float(np.mean(predicted)),
        "bias": float(np.mean(predicted - expected)),
        "std": float(np.std(predicted)),
        "rmse": float(np.sqrt(np.mean(np.square(predicted - expected)))),
    }


def fit_j23_harmonic(
    phase: np.ndarray,
    prediction: np.ndarray,
    *,
    true_amplitude: float,
) -> dict[str, float]:
    """Decompose J23 into its first harmonic and a DC offset.

    The analytical target is ``-true_amplitude * sin(phase)``. Phase error is
    reported relative to that negative sine and wrapped to ``[-pi, pi)``.
    """
    angles = np.asarray(phase, dtype=float).reshape(-1)
    predicted = np.asarray(prediction, dtype=float).reshape(-1)
    design = np.column_stack((np.sin(angles), np.cos(angles), np.ones_like(angles)))
    sine_coefficient, cosine_coefficient, offset = np.linalg.lstsq(
        design, predicted, rcond=None
    )[0]
    fitted = design @ np.array([sine_coefficient, cosine_coefficient, offset])
    amplitude = float(math.hypot(sine_coefficient, cosine_coefficient))
    predicted_phase = math.atan2(cosine_coefficient, sine_coefficient)
    residual_rms = float(np.sqrt(np.mean(np.square(predicted - fitted))))
    target = -float(true_amplitude) * np.sin(angles)
    return {
        "amplitude": amplitude,
        "amplitude_ratio": amplitude / float(true_amplitude),
        "phase_error_radians": float(wrap_phase(predicted_phase - np.pi)),
        "phase_error_degrees": float(np.degrees(wrap_phase(predicted_phase - np.pi))),
        "dc_offset": float(offset),
        "harmonic_r2": coefficient_of_determination(predicted, fitted),
        "truth_r2": coefficient_of_determination(target, predicted),
        "residual_rms": residual_rms,
        "rmse": float(np.sqrt(np.mean(np.square(predicted - target)))),
    }


def compute_component_diagnostics(
    states: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    omega: float,
    gamma: float,
) -> dict[str, dict[str, float]]:
    """Compute interpretable diagnostics for J21, J22, and J23."""
    values = np.asarray(states)
    true_jacobians = np.asarray(truth)
    predicted_jacobians = np.asarray(prediction)
    if true_jacobians.shape != predicted_jacobians.shape:
        raise ValueError("True and predicted Jacobians must have matching shapes")
    if true_jacobians.shape[-2:] != (3, 3) or values.shape[-1] != 3:
        raise ValueError("Expected augmented three-dimensional Duffing data")
    phase = np.mod(float(omega) * values[..., 2], 2.0 * np.pi)
    return {
        "j21": fit_j21(
            values[..., 0],
            predicted_jacobians[..., 1, 0],
            true_jacobians[..., 1, 0],
        ),
        "j22": fit_j22(
            predicted_jacobians[..., 1, 1], true_jacobians[..., 1, 1]
        ),
        "j23": fit_j23_harmonic(
            phase,
            predicted_jacobians[..., 1, 2],
            true_amplitude=float(gamma) * float(omega),
        ),
    }


def compute_matrix_diagnostics(
    truth: np.ndarray, prediction: np.ndarray
) -> list[list[dict[str, float]]]:
    """Return per-entry error and structural-leakage summaries."""
    true_jacobians = np.asarray(truth, dtype=float)
    predicted_jacobians = np.asarray(prediction, dtype=float)
    if true_jacobians.shape != predicted_jacobians.shape:
        raise ValueError("True and predicted Jacobians must have matching shapes")
    full_true_rms = float(np.sqrt(np.mean(np.square(true_jacobians))))
    matrix: list[list[dict[str, float]]] = []
    for row in range(3):
        current = []
        for column in range(3):
            expected = true_jacobians[..., row, column]
            predicted = predicted_jacobians[..., row, column]
            error = predicted - expected
            rmse = float(np.sqrt(np.mean(np.square(error))))
            current.append(
                {
                    "rmse": rmse,
                    "normalized_rmse": rmse / full_true_rms,
                    "mae": float(np.mean(np.abs(error))),
                    "bias": float(np.mean(error)),
                    "predicted_rms": float(np.sqrt(np.mean(np.square(predicted)))),
                    "true_rms": float(np.sqrt(np.mean(np.square(expected)))),
                }
            )
        matrix.append(current)
    return matrix


def discover_final_checkpoints(
    root: str | Path,
    *,
    artifact_project: str = "JacobianODE-nonautonomous-duffing",
) -> dict[tuple[float, int], Path]:
    """Discover the exact mean-validation checkpoint for all final models."""
    final_root = Path(root)
    discovered: dict[tuple[float, int], Path] = {}
    for noise in NOISE_LEVELS:
        for run_number in RUN_NUMBERS:
            run_root = final_root / f"noise_{noise}" / f"seed_{run_number}"
            candidates = sorted(
                run_root.glob(
                    f"artifacts/{artifact_project}/*/checkpoints/epoch=*.ckpt"
                )
            )
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected one mean-validation checkpoint for noise={noise}, "
                    f"run={run_number}; found {len(candidates)}"
                )
            discovered[(noise, run_number)] = candidates[0]
    return discovered


def validate_export_manifest(
    manifest: Mapping[str, Any],
    *,
    condition_names: tuple[str, ...] = CONDITION_NAMES,
) -> None:
    """Validate the public data manifest before the site consumes it."""
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported diagnostic export schema")
    if tuple(manifest.get("noise_levels", ())) != NOISE_LEVELS:
        raise ValueError("Diagnostic export has unexpected noise levels")
    if tuple(manifest.get("conditions", ())) != condition_names:
        raise ValueError("Diagnostic export has unexpected conditions")
    if manifest.get("model_count") != len(NOISE_LEVELS) * len(RUN_NUMBERS):
        raise ValueError("Diagnostic export must contain all fifteen models")
    if manifest.get("trajectory_count_per_condition") != 8:
        raise ValueError("Diagnostic export must contain eight trajectories per condition")

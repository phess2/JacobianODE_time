"""Metrics and diagnostics for augmented non-autonomous systems."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def validate_forcing_phase_split(split: Any) -> None:
    """Validate the paired half-open initial-phase evaluation contract."""
    if split.get("units") != "radians":
        raise ValueError("Forcing phase split units must be 'radians'")
    period = float(split.period)
    train = np.asarray(split.training_initial_phase_range, dtype=float)
    ordinary = np.asarray(split.ordinary_initial_phase_range, dtype=float)
    heldout = np.asarray(split.heldout_initial_phase_range, dtype=float)
    for name, bounds in (
        ("training", train),
        ("ordinary", ordinary),
        ("heldout", heldout),
    ):
        if bounds.shape != (2,) or bounds[0] < 0.0 or bounds[0] >= bounds[1]:
            raise ValueError(f"Invalid {name} initial forcing-phase range")
        if bounds[1] > period:
            raise ValueError(f"{name} initial forcing-phase range exceeds one period")
    if not np.array_equal(train, ordinary):
        raise ValueError("Ordinary held-out initial phases must match training")
    if max(train[0], heldout[0]) < min(train[1], heldout[1]):
        raise ValueError("Training and held-out initial forcing phases overlap")


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.square(y_true - y_pred)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(_mse(y_true, y_pred)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    centered = y_true - np.mean(y_true)
    denominator = float(np.sum(np.square(centered)))
    if denominator == 0.0:
        return float("nan")
    return float(1.0 - np.sum(np.square(y_true - y_pred)) / denominator)


def _normalized_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    reference_rms = float(np.sqrt(np.mean(np.square(y_true))))
    if reference_rms == 0.0:
        return float("nan")
    return float(np.sqrt(_mse(y_true, y_pred)) / reference_rms)


def _correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    if np.std(true_flat) == 0.0 or np.std(pred_flat) == 0.0:
        return float("nan")
    return float(np.corrcoef(true_flat, pred_flat)[0, 1])


def compute_augmented_jacobian_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    physical_state_dim: int = 2,
    time_index: int = 2,
    forcing_index: tuple[int, int] = (1, 2),
) -> dict[str, float]:
    """Compute full and partitioned metrics for an augmented Jacobian."""
    if hasattr(y_true, "detach"):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.shape != pred.shape or true.shape[-2:] != (time_index + 1, time_index + 1):
        raise ValueError("Expected matching square augmented Jacobians")

    block_true = true[..., :physical_state_dim, :physical_state_dim]
    block_pred = pred[..., :physical_state_dim, :physical_state_dim]
    learnable_true = true[..., :physical_state_dim, :]
    learnable_pred = pred[..., :physical_state_dim, :]
    time_true = true[..., :physical_state_dim, time_index]
    time_pred = pred[..., :physical_state_dim, time_index]
    x_time_true = true[..., 0, time_index]
    x_time_pred = pred[..., 0, time_index]
    forcing_true = true[..., forcing_index[0], forcing_index[1]]
    forcing_pred = pred[..., forcing_index[0], forcing_index[1]]
    final_pred = pred[..., time_index, :]

    true_forcing_std = float(np.std(forcing_true))
    pred_forcing_std = float(np.std(forcing_pred))
    if true_forcing_std == 0.0 or pred_forcing_std == 0.0:
        forcing_correlation = float("nan")
    else:
        forcing_correlation = _correlation(forcing_true, forcing_pred)
    true_full_rms = float(np.sqrt(np.mean(np.square(true))))
    final_row_rms = float(np.sqrt(np.mean(np.square(final_pred))))

    metrics = {
        "full_mse": _mse(true, pred),
        "full_rmse": _rmse(true, pred),
        "full_r2": _r2(true, pred),
        "full_nrmse": _normalized_rmse(true, pred),
        "physical_block_mse": _mse(block_true, block_pred),
        "physical_block_rmse": _rmse(block_true, block_pred),
        "physical_block_r2": _r2(block_true, block_pred),
        "physical_block_nrmse": _normalized_rmse(block_true, block_pred),
        "learnable_block_mse": _mse(learnable_true, learnable_pred),
        "learnable_block_rmse": _rmse(learnable_true, learnable_pred),
        "learnable_block_r2": _r2(learnable_true, learnable_pred),
        "learnable_block_nrmse": _normalized_rmse(learnable_true, learnable_pred),
        "learnable_block_correlation": _correlation(learnable_true, learnable_pred),
        "time_column_mse": _mse(time_true, time_pred),
        "time_column_rmse": _rmse(time_true, time_pred),
        "time_column_r2": _r2(time_true, time_pred),
        "time_column_nrmse": _normalized_rmse(time_true, time_pred),
        "x_time_pred_max_abs": float(np.max(np.abs(x_time_pred))),
        "forcing_entry_mse": _mse(forcing_true, forcing_pred),
        "forcing_entry_rmse": _rmse(forcing_true, forcing_pred),
        "forcing_entry_r2": _r2(forcing_true, forcing_pred),
        "forcing_entry_nrmse": _normalized_rmse(forcing_true, forcing_pred),
        "forcing_entry_correlation": forcing_correlation,
        "forcing_entry_amplitude_ratio": (
            pred_forcing_std / true_forcing_std if true_forcing_std > 0.0 else float("nan")
        ),
        "true_full_rms": true_full_rms,
        "final_row_rms": final_row_rms,
        "final_row_max_abs": float(np.max(np.abs(final_pred))),
        "final_row_relative_rms": (
            final_row_rms / true_full_rms if true_full_rms > 0.0 else float("nan")
        ),
    }

    for name, index in {
        "x_x": (0, 0),
        "x_v": (0, 1),
        "x_time": (0, time_index),
        "v_x": (1, 0),
        "v_v": (1, 1),
    }.items():
        entry_true = true[..., index[0], index[1]]
        entry_pred = pred[..., index[0], index[1]]
        metrics[f"{name}_rmse"] = _rmse(entry_true, entry_pred)
        metrics[f"{name}_r2"] = _r2(entry_true, entry_pred)
        metrics[f"{name}_true_mean"] = float(np.mean(entry_true))
        metrics[f"{name}_pred_mean"] = float(np.mean(entry_pred))
        metrics[f"{name}_pred_std"] = float(np.std(entry_pred))
    return metrics


def compute_explicit_forcing_jacobian_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    physical_state_dim: int = 2,
    forcing_input_index: int = 2,
    quadrature_input_index: int = 3,
    forcing_index: tuple[int, int] = (1, 2),
    fixed_row_indices: tuple[int, ...] = (2, 3),
) -> dict[str, float]:
    """Compute metrics for an autonomous system with an explicit known drive."""
    if hasattr(y_true, "detach"):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.shape != pred.shape or true.shape[-2] != true.shape[-1]:
        raise ValueError("Expected matching square explicit-forcing Jacobians")
    dimension = true.shape[-1]
    if not 0 <= forcing_input_index < dimension:
        raise ValueError("forcing_input_index is outside the Jacobian")
    if not 0 <= quadrature_input_index < dimension:
        raise ValueError("quadrature_input_index is outside the Jacobian")
    if any(not 0 <= index < dimension for index in fixed_row_indices):
        raise ValueError("fixed_row_indices are outside the Jacobian")

    block_true = true[..., :physical_state_dim, :physical_state_dim]
    block_pred = pred[..., :physical_state_dim, :physical_state_dim]
    learned_true = true[..., :physical_state_dim, :]
    learned_pred = pred[..., :physical_state_dim, :]
    forcing_column_true = true[..., :physical_state_dim, forcing_input_index]
    forcing_column_pred = pred[..., :physical_state_dim, forcing_input_index]
    forcing_columns_true = true[
        ..., :physical_state_dim, [forcing_input_index, quadrature_input_index]
    ]
    forcing_columns_pred = pred[
        ..., :physical_state_dim, [forcing_input_index, quadrature_input_index]
    ]
    forcing_true = true[..., forcing_index[0], forcing_index[1]]
    forcing_pred = pred[..., forcing_index[0], forcing_index[1]]
    # The structural rows are emitted in the network dtype. Compare against the
    # analytic rows represented in that same dtype so an unlearned float32 0.8
    # is reported as exactly fixed rather than as float32-vs-float64 roundoff.
    fixed_true = true[..., list(fixed_row_indices), :].astype(pred.dtype)
    fixed_pred = pred[..., list(fixed_row_indices), :]

    metrics = {
        "full_mse": _mse(true, pred),
        "full_rmse": _rmse(true, pred),
        "full_r2": _r2(true, pred),
        "full_nrmse": _normalized_rmse(true, pred),
        "physical_block_mse": _mse(block_true, block_pred),
        "physical_block_rmse": _rmse(block_true, block_pred),
        "physical_block_r2": _r2(block_true, block_pred),
        "physical_block_nrmse": _normalized_rmse(block_true, block_pred),
        "learnable_block_mse": _mse(learned_true, learned_pred),
        "learnable_block_rmse": _rmse(learned_true, learned_pred),
        "learnable_block_r2": _r2(learned_true, learned_pred),
        "learnable_block_nrmse": _normalized_rmse(learned_true, learned_pred),
        "learnable_block_correlation": _correlation(learned_true, learned_pred),
        "forcing_column_mse": _mse(forcing_column_true, forcing_column_pred),
        "forcing_column_rmse": _rmse(forcing_column_true, forcing_column_pred),
        "forcing_column_nrmse": _normalized_rmse(
            forcing_column_true, forcing_column_pred
        ),
        "forcing_columns_rmse": _rmse(forcing_columns_true, forcing_columns_pred),
        "forcing_columns_r2": _r2(forcing_columns_true, forcing_columns_pred),
        "forcing_columns_nrmse": _normalized_rmse(
            forcing_columns_true, forcing_columns_pred
        ),
        "forcing_entry_mse": _mse(forcing_true, forcing_pred),
        "forcing_entry_rmse": _rmse(forcing_true, forcing_pred),
        "forcing_entry_nrmse": _normalized_rmse(forcing_true, forcing_pred),
        "forcing_entry_r2": _r2(forcing_true, forcing_pred),
        "forcing_entry_correlation": _correlation(forcing_true, forcing_pred),
        "forcing_entry_true_mean": float(np.mean(forcing_true)),
        "forcing_entry_pred_mean": float(np.mean(forcing_pred)),
        "forcing_entry_pred_std": float(np.std(forcing_pred)),
        "forcing_entry_bias": float(np.mean(forcing_pred - forcing_true)),
        "fixed_rows_rmse": _rmse(fixed_true, fixed_pred),
        "fixed_rows_max_abs_error": float(np.max(np.abs(fixed_pred - fixed_true))),
    }
    for name, index in {
        "x_x": (0, 0),
        "x_v": (0, 1),
        "x_forcing": (0, forcing_input_index),
        "x_quadrature": (0, quadrature_input_index),
        "v_forcing": (1, forcing_input_index),
        "v_x": (1, 0),
        "v_v": (1, 1),
        "v_quadrature": (1, quadrature_input_index),
    }.items():
        entry_true = true[..., index[0], index[1]]
        entry_pred = pred[..., index[0], index[1]]
        metrics[f"{name}_rmse"] = _rmse(entry_true, entry_pred)
        metrics[f"{name}_nrmse"] = _normalized_rmse(entry_true, entry_pred)
        metrics[f"{name}_r2"] = _r2(entry_true, entry_pred)
        metrics[f"{name}_correlation"] = _correlation(entry_true, entry_pred)
        metrics[f"{name}_true_mean"] = float(np.mean(entry_true))
        metrics[f"{name}_pred_mean"] = float(np.mean(entry_pred))
        metrics[f"{name}_pred_std"] = float(np.std(entry_pred))
    return metrics


def save_time_jacobian_diagnostic(
    states: np.ndarray,
    true_jacobians: np.ndarray,
    predicted_jacobians: np.ndarray,
    output_path: str | Path,
    *,
    omega: float,
) -> Path:
    """Plot key learned Jacobian entries against time and forcing phase."""
    states = np.asarray(states)
    true = np.asarray(true_jacobians)
    pred = np.asarray(predicted_jacobians)
    if states.shape[:-1] != true.shape[:-2] or true.shape != pred.shape:
        raise ValueError("States and Jacobians must have matching sample axes")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time = states[0, :, 2]
    phase = np.mod(omega * states[..., 2].reshape(-1), 2.0 * np.pi)
    order = np.argsort(phase)

    entries = (
        (0, 1, r"$J[x,v]$"),
        (1, 0, r"$J[v,x]$"),
        (1, 1, r"$J[v,v]$"),
        (0, 2, r"$J[x,t]$"),
        (1, 2, r"$J[v,t]$"),
    )
    figure, axes = plt.subplots(5, 2, figsize=(12, 15), constrained_layout=True)
    for row, (state_row, state_column, label) in enumerate(entries):
        axes[row, 0].plot(
            time,
            true[0, :, state_row, state_column],
            color="black",
            label="true",
        )
        axes[row, 0].plot(
            time,
            pred[0, :, state_row, state_column],
            color="tab:orange",
            alpha=0.9,
            label="predicted",
        )
        phase_true = true[..., state_row, state_column].reshape(-1)[order]
        phase_pred = pred[..., state_row, state_column].reshape(-1)[order]
        axes[row, 1].plot(phase[order], phase_true, color="black", linewidth=2)
        axes[row, 1].scatter(
            phase[order],
            phase_pred,
            color="tab:orange",
            s=3,
            alpha=0.18,
            rasterized=True,
        )
        axes[row, 0].set_ylabel(label)
        axes[row, 1].set_ylabel(label)
        axes[row, 0].grid(alpha=0.2)
        axes[row, 1].grid(alpha=0.2)
    axes[0, 0].legend(loc="upper right")
    axes[0, 0].set_title("Held-out trajectory versus augmented time")
    axes[0, 1].set_title("All held-out samples versus forcing phase")
    axes[-1, 0].set_xlabel("augmented time t")
    axes[-1, 1].set_xlabel(r"forcing phase $\omega t \;\mathrm{mod}\;2\pi$")
    figure.suptitle("Linear forced oscillator: learned Jacobian audit")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def save_jacobian_entry_comparison(
    states: np.ndarray,
    true_jacobians: np.ndarray,
    predicted_jacobians: np.ndarray,
    output_path: str | Path,
    *,
    title: str,
    state_labels: tuple[str, ...] = ("x", "v", "t"),
    trajectory_index: int = 0,
    horizontal_values: np.ndarray | None = None,
    horizontal_label: str = "augmented time t",
    shared_y_axis: bool = False,
) -> Path:
    """Plot every analytical Jacobian entry against one or more estimates.

    The displayed trajectory is selected by ``trajectory_index``. Panel RMSEs
    use every supplied held-out trajectory and time point. Predictions may have
    the same shape as ``true_jacobians`` for one model or an additional leading
    model axis for an ensemble. Set ``shared_y_axis`` to compare every entry on
    one common vertical scale.
    """
    states = np.asarray(states)
    true = np.asarray(true_jacobians)
    predicted = np.asarray(predicted_jacobians)
    if states.ndim != 3 or true.ndim != 4:
        raise ValueError("Expected trajectory-major states and Jacobians")
    if states.shape[:-1] != true.shape[:-2]:
        raise ValueError("States and Jacobians must have matching sample axes")
    if true.shape[-2] != true.shape[-1]:
        raise ValueError("Expected square Jacobians")
    dimensions = true.shape[-1]
    if len(state_labels) != dimensions:
        raise ValueError("State labels must match the Jacobian dimension")
    if predicted.shape == true.shape:
        predicted = predicted[np.newaxis, ...]
    elif predicted.shape[1:] != true.shape:
        raise ValueError("Predictions must match truth, with an optional model axis")
    if not 0 <= trajectory_index < states.shape[0]:
        raise IndexError("trajectory_index is outside the held-out trajectory set")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if horizontal_values is None:
        horizontal_values = states[trajectory_index, :, -1]
    horizontal_values = np.asarray(horizontal_values)
    if horizontal_values.shape != (states.shape[1],):
        raise ValueError("horizontal_values must have one value per trajectory sample")
    figure, axes = plt.subplots(
        dimensions,
        dimensions,
        figsize=(4.5 * dimensions, 3.2 * dimensions),
        sharex=True,
        sharey=shared_y_axis,
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    for row in range(dimensions):
        for column in range(dimensions):
            axis = axes[row, column]
            expected = true[..., row, column]
            estimates = predicted[..., row, column]
            estimate_mean = np.mean(estimates, axis=0)
            axis.plot(
                horizontal_values,
                expected[trajectory_index],
                color="black",
                linewidth=2.0,
                label="analytical",
            )
            axis.plot(
                horizontal_values,
                estimate_mean[trajectory_index],
                color="tab:orange",
                linewidth=1.25,
                label="estimated" if predicted.shape[0] == 1 else "estimated mean",
            )
            if predicted.shape[0] > 1:
                axis.fill_between(
                    horizontal_values,
                    np.min(estimates[:, trajectory_index], axis=0),
                    np.max(estimates[:, trajectory_index], axis=0),
                    color="tab:orange",
                    alpha=0.18,
                    linewidth=0,
                    label="estimated range",
                )
            per_model_rmse = np.sqrt(
                np.mean(np.square(estimates - expected[np.newaxis, ...]), axis=(1, 2))
            )
            metric_text = f"supplied-point RMSE={per_model_rmse[0]:.3g}"
            if predicted.shape[0] > 1:
                metric_text = (
                    f"run RMSE={np.mean(per_model_rmse):.3g}"
                    f"±{np.std(per_model_rmse, ddof=1):.2g}"
                )
            axis.text(
                0.02,
                0.96,
                metric_text,
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
            axis.set_title(
                rf"$\partial f_{{{state_labels[row]}}}/\partial {state_labels[column]}$"
            )
            axis.grid(alpha=0.2)
            if column == 0:
                axis.set_ylabel("Jacobian value")
            if row == dimensions - 1:
                axis.set_xlabel(horizontal_label)
    axes[0, 0].legend(loc="best", fontsize=8)
    figure.suptitle(title)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def save_forced_duffing_diagnostic(
    values: np.ndarray,
    equation: Any,
    output_path: str | Path,
    *,
    max_trajectories: int = 3,
) -> Path:
    """Save augmented oscillator trajectories alongside their periodic forcing."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = min(max_trajectories, values.shape[0])

    figure, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    explicit_forcing = hasattr(equation, "forcing_input_index") and not hasattr(
        equation, "time_index"
    )
    for trajectory in values[:count]:
        if explicit_forcing:
            horizontal = np.arange(trajectory.shape[0])
        else:
            horizontal = trajectory[:, equation.time_index]
        derivatives = equation.rhs(trajectory, 0.0)
        if hasattr(equation, "k"):
            forcing = (
                derivatives[:, 1]
                + float(equation.k) * trajectory[:, 0]
                + float(equation.c) * trajectory[:, 1]
            )
        else:
            forcing = (
                derivatives[:, 1]
                + float(equation.delta) * trajectory[:, 1]
                + float(equation.alpha) * trajectory[:, 0]
                + float(equation.beta) * trajectory[:, 0] ** 3
            )
        axes[0].plot(horizontal, trajectory[:, 0], alpha=0.85)
        axes[1].plot(horizontal, trajectory[:, 1], alpha=0.85)
        axes[2].plot(horizontal, forcing, alpha=0.85)
    axes[0].set_ylabel("x")
    axes[1].set_ylabel("v")
    axes[2].set_ylabel("forcing")
    axes[2].set_xlabel("sample index" if explicit_forcing else "augmented time t")
    figure.suptitle("Periodically forced trajectories and drive")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path

"""Verify and visualize the matched Fourier raw-time/periodic-phase contract."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-fourier-phase-preflight-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-fourier-phase-preflight-cache")

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from JacobianODE.jacobians.core import initialize_config, load_config
from JacobianODE.jacobians.data import make_training_sampling_trajectories
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = (
    REPOSITORY_ROOT / "outputs/linear_forced_oscillator/fourier_phase/preflight"
)
OUTPUT_PATH = OUTPUT_ROOT / "preflight.json"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _time_harmonics(
    time: np.ndarray,
    omega: float,
    cosine_coefficients: np.ndarray,
    sine_coefficients: np.ndarray,
) -> np.ndarray:
    harmonics = np.arange(1, len(cosine_coefficients) + 1, dtype=float)
    phase = omega * np.asarray(time)[..., np.newaxis] * harmonics
    return cosine_coefficients * np.cos(phase) + sine_coefficients * np.sin(phase)


def _polynomial_forcing(
    cosine: np.ndarray,
    sine: np.ndarray,
    cosine_coefficients: np.ndarray,
    sine_coefficients: np.ndarray,
) -> np.ndarray:
    forcing = np.zeros_like(np.asarray(cosine), dtype=float)
    cosine_previous = np.ones_like(forcing)
    sine_previous = np.zeros_like(forcing)
    for a_k, b_k in zip(cosine_coefficients, sine_coefficients):
        cosine_harmonic = cosine * cosine_previous - sine * sine_previous
        sine_harmonic = sine * cosine_previous + cosine * sine_previous
        forcing += a_k * cosine_harmonic + b_k * sine_harmonic
        cosine_previous = cosine_harmonic
        sine_previous = sine_harmonic
    return forcing


def _forcing_derivatives(
    cosine: np.ndarray,
    sine: np.ndarray,
    cosine_coefficients: np.ndarray,
    sine_coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    derivative_cosine = np.zeros_like(np.asarray(cosine), dtype=float)
    derivative_sine = np.zeros_like(np.asarray(sine), dtype=float)
    cosine_previous = np.ones_like(derivative_cosine)
    sine_previous = np.zeros_like(derivative_sine)
    for index, (a_k, b_k) in enumerate(
        zip(cosine_coefficients, sine_coefficients), start=1
    ):
        derivative_cosine += index * (
            a_k * cosine_previous + b_k * sine_previous
        )
        derivative_sine += index * (
            -a_k * sine_previous + b_k * cosine_previous
        )
        cosine_harmonic = cosine * cosine_previous - sine * sine_previous
        sine_harmonic = sine * cosine_previous + cosine * sine_previous
        cosine_previous = cosine_harmonic
        sine_previous = sine_harmonic
    return derivative_cosine, derivative_sine


def _save_plot(
    path: Path,
    time: np.ndarray,
    series: list[tuple[np.ndarray, str]],
    *,
    ylabel: str,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for values, label in series:
        axis.plot(time, values, linewidth=1.5, label=label)
    axis.set_xlabel("time")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(alpha=0.2)
    if len(series) > 1:
        axis.legend(ncol=min(4, len(series)))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _finite_difference_jacobian(equation: Any, state: np.ndarray) -> np.ndarray:
    epsilon = 1.0e-6
    basis = np.eye(state.size)
    return np.column_stack(
        [
            (
                equation.rhs(state + epsilon * direction, 0.0)
                - equation.rhs(state - epsilon * direction, 0.0)
            )
            / (2.0 * epsilon)
            for direction in basis
        ]
    )


def main() -> None:
    phase_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_fourier_phase"])
    )
    raw_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_fourier_raw_time"])
    )
    phase_equation, phase_solution, phase_dt = make_training_sampling_trajectories(
        phase_cfg, save_file=False, verbose=False
    )
    raw_equation, raw_solution, raw_dt = make_training_sampling_trajectories(
        raw_cfg, save_file=False, verbose=False
    )
    phase_values = np.asarray(phase_solution["values"])
    raw_values = np.asarray(raw_solution["values"])
    a = np.asarray(phase_equation.cosine_coefficients)
    b = np.asarray(phase_equation.sine_coefficients)
    omega = float(phase_equation.omega)

    expected_phase = np.stack(
        (np.cos(omega * raw_values[..., 2]), np.sin(omega * raw_values[..., 2])),
        axis=-1,
    )
    direct_forcing = np.sum(
        _time_harmonics(raw_values[..., 2], omega, a, b), axis=-1
    )
    polynomial_forcing = _polynomial_forcing(
        phase_values[..., 2], phase_values[..., 3], a, b
    )

    off_circle_state = np.array([0.4, -0.3, 0.63, -0.27])
    analytic_jacobian = phase_equation.jac(off_circle_state, 0.0)
    numerical_jacobian = _finite_difference_jacobian(
        phase_equation, off_circle_state
    )

    model = make_model(
        phase_cfg, float(phase_dt), eq=phase_equation, mu=0, sigma=1
    )
    states = torch.as_tensor(
        phase_values[:2, :5], dtype=next(model.parameters()).dtype
    )
    predicted = model.get_pred_jacs(states).detach().cpu().numpy()
    true = phase_equation.jac(phase_values[:2, :5], np.arange(5))
    fixed_rows_analytic_precision_error = float(
        np.max(np.abs(predicted[..., 2:, :] - true[..., 2:, :]))
    )
    configured_fixed_rows = (
        model.model.fixed_final_jacobian_rows.detach().cpu().numpy()
    )
    fixed_rows_buffer_max_abs_error = float(
        np.max(
            np.abs(
                predicted[..., 2:, :]
                - np.broadcast_to(configured_fixed_rows, predicted[..., 2:, :].shape)
            )
        )
    )
    learned_output_count = int(model.model.layers[-1].out_features)

    rng = np.random.default_rng(2026)
    harmonics = np.arange(1, 5, dtype=float)
    raw_a = rng.normal(0.0, 1.0 / harmonics)
    raw_b = rng.normal(0.0, 1.0 / harmonics)
    expected_scale = 0.3 / np.sqrt(np.sum(raw_a**2 + raw_b**2))
    expected_a = raw_a * expected_scale
    expected_b = raw_b * expected_scale

    plot_time = np.linspace(0.0, 4.0 * 2.0 * np.pi / omega, 1601)
    plot_phase = omega * plot_time
    plot_cosine = np.cos(plot_phase)
    plot_sine = np.sin(plot_phase)
    harmonic_contributions = _time_harmonics(plot_time, omega, a, b)
    plot_forcing = np.sum(harmonic_contributions, axis=-1)
    derivative_cosine, derivative_sine = _forcing_derivatives(
        plot_cosine, plot_sine, a, b
    )
    plot_paths = {
        "forcing": OUTPUT_ROOT / "forcing_over_four_periods.png",
        "harmonics": OUTPUT_ROOT / "harmonic_contributions.png",
        "phase": OUTPUT_ROOT / "phase_coordinates.png",
        "du_dc": OUTPUT_ROOT / "true_du_dc.png",
        "du_ds": OUTPUT_ROOT / "true_du_ds.png",
    }
    _save_plot(
        plot_paths["forcing"],
        plot_time,
        [(plot_forcing, "u(t)")],
        ylabel="forcing",
        title="Reproducible four-harmonic forcing",
    )
    _save_plot(
        plot_paths["harmonics"],
        plot_time,
        [
            (harmonic_contributions[:, index], f"k={index + 1}")
            for index in range(4)
        ],
        ylabel="harmonic contribution",
        title="Individual Fourier harmonics",
    )
    _save_plot(
        plot_paths["phase"],
        plot_time,
        [(plot_cosine, "c"), (plot_sine, "s")],
        ylabel="phase coordinate",
        title="Exact periodic phase coordinates",
    )
    _save_plot(
        plot_paths["du_dc"],
        plot_time,
        [(derivative_cosine, "∂u/∂c")],
        ylabel="derivative",
        title="True ambient forcing derivative with respect to c",
    )
    _save_plot(
        plot_paths["du_ds"],
        plot_time,
        [(derivative_sine, "∂u/∂s")],
        ylabel="derivative",
        title="True ambient forcing derivative with respect to s",
    )

    metrics = {
        "physical_max_abs_difference": float(
            np.max(np.abs(phase_values[..., :2] - raw_values[..., :2]))
        ),
        "phase_max_abs_difference": float(
            np.max(np.abs(phase_values[..., 2:] - expected_phase))
        ),
        "circle_max_abs_error": float(
            np.max(np.abs(np.sum(phase_values[..., 2:] ** 2, axis=-1) - 1.0))
        ),
        "polynomial_vs_time_forcing_max_abs_error": float(
            np.max(np.abs(polynomial_forcing - direct_forcing))
        ),
        "analytic_jacobian_finite_difference_max_abs_error": float(
            np.max(np.abs(analytic_jacobian - numerical_jacobian))
        ),
        "fixed_rows_buffer_max_abs_error": fixed_rows_buffer_max_abs_error,
        "fixed_rows_analytic_precision_error": fixed_rows_analytic_precision_error,
        "learned_output_count": learned_output_count,
        "phase_training_shape": list(phase_values.shape),
        "raw_time_training_shape": list(raw_values.shape),
        "phase_sampled_dt": float(phase_dt),
        "raw_time_sampled_dt": float(raw_dt),
        "forcing_rms_dense_grid": float(np.sqrt(np.mean(plot_forcing**2))),
        "forcing_rms_analytic": float(np.sqrt(0.5 * np.sum(a**2 + b**2))),
    }
    tolerance = 2.0e-9
    checks = {
        "seeded_coefficients_match_config": bool(
            np.array_equal(a, expected_a) and np.array_equal(b, expected_b)
        ),
        "fourier_and_polynomial_forcing_agree": bool(
            metrics["polynomial_vs_time_forcing_max_abs_error"] < 1.0e-14
        ),
        "physical_trajectories_match": bool(
            metrics["physical_max_abs_difference"] == 0.0
        ),
        "phase_is_exact_transform": bool(metrics["phase_max_abs_difference"] == 0.0),
        "unit_circle_to_numerical_precision": bool(
            metrics["circle_max_abs_error"] <= 4.0 * np.finfo(np.float64).eps
        ),
        "analytic_ambient_jacobian_is_correct": bool(
            metrics["analytic_jacobian_finite_difference_max_abs_error"] < tolerance
        ),
        "bottom_two_rows_are_exactly_fixed": bool(
            fixed_rows_buffer_max_abs_error == 0.0
        ),
        "network_learns_only_eight_top_row_entries": bool(
            learned_output_count == 8
        ),
        "matched_sampled_dt": bool(float(phase_dt) == float(raw_dt)),
        "rms_matches_prior_sinusoid": bool(
            np.isclose(metrics["forcing_rms_analytic"], 0.3 / np.sqrt(2.0))
        ),
    }
    payload = {
        "complete": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "forcing": {
            "omega_0": omega,
            "forcing_seed": int(phase_equation.forcing_seed),
            "harmonic_count": int(phase_equation.harmonic_count),
            "raw_cosine_draws": raw_a.tolist(),
            "raw_sine_draws": raw_b.tolist(),
            "coefficient_scale": float(phase_equation.coefficient_scale),
            "cosine_coefficients": a.tolist(),
            "sine_coefficients": b.tolist(),
            "target_rms": float(phase_equation.target_rms),
            "reference_amplitude": float(phase_equation.reference_amplitude),
        },
        "resolved_flow_config": OmegaConf.to_container(
            phase_cfg.data.flow, resolve=True
        ),
        "plots": {name: str(path) for name, path in plot_paths.items()},
    }
    _atomic_json(OUTPUT_PATH, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["complete"]:
        raise SystemExit("Fourier periodic-phase preflight failed")


if __name__ == "__main__":
    main()

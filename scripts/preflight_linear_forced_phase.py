"""Verify the exact-unit-phase oscillator contract before training."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-forced-phase-preflight-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-forced-phase-preflight-cache")

import numpy as np
import torch
from hydra.utils import instantiate

from JacobianODE.jacobians.core import initialize_config, load_config
from JacobianODE.jacobians.data import make_training_sampling_trajectories
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = (
    REPOSITORY_ROOT
    / "outputs/linear_forced_oscillator/phase/preflight/preflight.json"
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    phase_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_phase"])
    )
    raw_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_phase_raw_time_control"])
    )
    phase_eq, phase_solution, phase_dt = make_training_sampling_trajectories(
        phase_cfg, save_file=False, verbose=False
    )
    raw_eq, raw_solution, raw_dt = make_training_sampling_trajectories(
        raw_cfg, save_file=False, verbose=False
    )
    phase_values = np.asarray(phase_solution["values"])
    raw_values = np.asarray(raw_solution["values"])

    expected_phase = np.stack(
        (
            np.cos(float(phase_eq.omega) * raw_values[..., 2]),
            np.sin(float(phase_eq.omega) * raw_values[..., 2]),
        ),
        axis=-1,
    )
    physical_max_abs_difference = float(
        np.max(np.abs(phase_values[..., :2] - raw_values[..., :2]))
    )
    phase_max_abs_difference = float(
        np.max(np.abs(phase_values[..., 2:] - expected_phase))
    )
    circle_max_abs_error = float(
        np.max(np.abs(np.sum(np.square(phase_values[..., 2:]), axis=-1) - 1.0))
    )

    expected_jacobian = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, -0.2, 0.3, 0.0],
            [0.0, 0.0, 0.0, -1.2],
            [0.0, 0.0, 1.2, 0.0],
        ]
    )
    analytic_jacobian = phase_eq.jac(phase_values[0, 0], 0.0)
    analytic_jacobian_max_abs_error = float(
        np.max(np.abs(analytic_jacobian - expected_jacobian))
    )

    model = make_model(phase_cfg, float(phase_dt), eq=phase_eq, mu=0, sigma=1)
    states = torch.as_tensor(phase_values[:2, :5], dtype=next(model.parameters()).dtype)
    predicted = model.get_pred_jacs(states).detach().cpu().numpy()
    fixed_rows = predicted[..., 2:, :]
    configured_fixed = (
        model.model.fixed_final_jacobian_rows.detach().cpu().numpy()
    )
    expected_fixed = np.broadcast_to(configured_fixed, fixed_rows.shape)
    fixed_rows_max_abs_error = float(np.max(np.abs(fixed_rows - expected_fixed)))
    learned_parameter_count_for_fixed_rows = sum(
        parameter.numel()
        for name, parameter in model.model.named_parameters()
        if "fixed_final_jacobian_rows" in name
    )
    fixed_rows_are_registered_buffer = (
        "fixed_final_jacobian_rows" in dict(model.model.named_buffers())
    )
    learned_output_count = int(model.model.layers[-1].out_features)

    common_model_keys = (
        "hidden_dim",
        "num_layers",
        "residuals",
        "dropout",
        "activation",
    )
    matched_config_contracts = {
        "system_parameters": all(
            float(phase_cfg.data.flow[key]) == float(raw_cfg.data.flow[key])
            for key in ("k", "c", "amplitude", "omega", "dt", "random_state")
        ),
        "reference_trajectory_geometry": phase_cfg.data.trajectory_params
        == raw_cfg.data.trajectory_params,
        "training_sampling_geometry": phase_cfg.data.training_sampling.trajectory_params
        == raw_cfg.data.training_sampling.trajectory_params,
        "postprocessing_and_noise": phase_cfg.data.postprocessing
        == raw_cfg.data.postprocessing,
        "development_split": phase_cfg.data.train_test_params
        == raw_cfg.data.train_test_params,
        "heldout_contract": phase_cfg.evaluation.test_conditions
        == raw_cfg.evaluation.test_conditions,
        "architecture_hidden_layers": all(
            phase_cfg.model.params[key] == raw_cfg.model.params[key]
            for key in common_model_keys
        ),
        "optimizer_loss_and_loop_closure": phase_cfg.training.lightning
        == raw_cfg.training.lightning,
        "batch_and_convergence_settings": (
            phase_cfg.training.batch_size == raw_cfg.training.batch_size
            and phase_cfg.training.trainer_params == raw_cfg.training.trainer_params
            and phase_cfg.training.early_stopping == raw_cfg.training.early_stopping
            and phase_cfg.training.model_checkpoint == raw_cfg.training.model_checkpoint
        ),
    }

    checks = {
        "physical_trajectory_matches_raw_time": bool(
            physical_max_abs_difference == 0.0
        ),
        "phase_is_exact_time_transform": bool(phase_max_abs_difference == 0.0),
        "unit_circle_to_numerical_precision": bool(
            circle_max_abs_error <= 4.0 * np.finfo(np.float64).eps
        ),
        "analytic_jacobian_matches_requested_matrix": bool(
            analytic_jacobian_max_abs_error == 0.0
        ),
        "bottom_rows_are_exactly_fixed": bool(fixed_rows_max_abs_error == 0.0),
        "network_learns_only_eight_top_row_entries": bool(
            learned_output_count == 8
        ),
        "fixed_rows_are_an_immutable_model_buffer": bool(
            fixed_rows_are_registered_buffer
            and learned_parameter_count_for_fixed_rows == 0
        ),
        "all_nonrepresentation_experiment_contracts_match_raw_time": all(
            matched_config_contracts.values()
        ),
    }
    payload = {
        "complete": all(checks.values()),
        "checks": checks,
        "metrics": {
            "physical_max_abs_difference": physical_max_abs_difference,
            "phase_max_abs_difference": phase_max_abs_difference,
            "circle_max_abs_error": circle_max_abs_error,
            "analytic_jacobian_max_abs_error": analytic_jacobian_max_abs_error,
            "fixed_rows_max_abs_error": fixed_rows_max_abs_error,
            "learned_output_count": learned_output_count,
            "learned_parameter_count_for_fixed_rows": learned_parameter_count_for_fixed_rows,
            "fixed_rows_are_registered_buffer": fixed_rows_are_registered_buffer,
            "training_shape_phase": list(phase_values.shape),
            "training_shape_raw_time": list(raw_values.shape),
            "sampled_dt_phase": float(phase_dt),
            "sampled_dt_raw_time": float(raw_dt),
        },
        "system": {
            "amplitude": float(phase_eq.amplitude),
            "damping": float(phase_eq.c),
            "omega": float(phase_eq.omega),
        },
        "matched_config_contracts": matched_config_contracts,
    }
    _atomic_json(OUTPUT_PATH, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["complete"]:
        raise SystemExit("Phase preflight failed")


if __name__ == "__main__":
    main()

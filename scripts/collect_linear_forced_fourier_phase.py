"""Collect the matched five-seed Fourier raw-time and periodic-phase experiment."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-fourier-phase-collect-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-fourier-phase-collect-cache")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = (
    REPOSITORY_ROOT / "outputs/linear_forced_oscillator/fourier_phase"
)
PROJECT = "JacobianODE-linear-forced-fourier-phase"
RUN_NUMBERS = tuple(range(5))
CONDITION = "clean_heldout"
CONDITIONS = {
    "raw_time": {
        "experiment": "linear_forced_fourier_raw_time",
        "directory": "raw_time",
        "label": "raw time (x,v,t)",
    },
    "periodic_phase": {
        "experiment": "linear_forced_fourier_phase",
        "directory": "periodic_phase",
        "label": "known periodic phase (x,v,c,s)",
    },
}

COMMON_METRICS = (
    "trajectory/physical_free_run_mse",
    "trajectory/physical_r2_score",
    "jacobian/learnable_block_rmse",
    "jacobian/learnable_block_nrmse",
    "jacobian/learnable_block_r2",
    "jacobian/physical_block_rmse",
    "jacobian/physical_block_nrmse",
    "jacobian/physical_block_r2",
    "jacobian/x_x_rmse",
    "jacobian/x_v_rmse",
    "jacobian/v_x_rmse",
    "jacobian/v_v_rmse",
)
RAW_METRICS = (
    "jacobian/x_time_rmse",
    "jacobian/forcing_entry_rmse",
    "jacobian/forcing_entry_nrmse",
    "jacobian/forcing_entry_r2",
    "jacobian/forcing_entry_correlation",
    "jacobian/final_row_max_abs",
)
PHASE_METRICS = (
    "jacobian/x_forcing_rmse",
    "jacobian/x_quadrature_rmse",
    "jacobian/v_forcing_rmse",
    "jacobian/v_forcing_nrmse",
    "jacobian/v_forcing_r2",
    "jacobian/v_forcing_correlation",
    "jacobian/v_quadrature_rmse",
    "jacobian/v_quadrature_nrmse",
    "jacobian/v_quadrature_r2",
    "jacobian/v_quadrature_correlation",
    "jacobian/forcing_columns_rmse",
    "jacobian/forcing_columns_nrmse",
    "jacobian/forcing_columns_r2",
    "jacobian/fixed_rows_max_abs_error",
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _checkpoint(run_root: Path, result: dict[str, Any]) -> Path:
    project = result["wandb"]["project"]
    run_id = result["wandb"]["run_id"]
    candidates = sorted(
        (run_root / "artifacts" / project / run_id / "checkpoints").glob(
            "epoch=*.ckpt"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one authoritative primary checkpoint under {run_root}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _predict(model: torch.nn.Module, values: np.ndarray, device: torch.device) -> np.ndarray:
    dimension = values.shape[-1]
    flat = torch.as_tensor(
        values.reshape(-1, dimension),
        dtype=next(model.parameters()).dtype,
        device=device,
    )
    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, flat.shape[0], 2048):
            predictions.append(model.get_pred_jacs(flat[start : start + 2048]).cpu())
    return torch.cat(predictions).numpy().reshape(
        *values.shape[:-1], dimension, dimension
    )


def _summary(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    output = {}
    for metric in sorted(records[0]):
        samples = np.asarray([record[metric] for record in records], dtype=float)
        finite = samples[np.isfinite(samples)]
        output[metric] = {
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "sample_sd": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
            "minimum": float(np.min(finite)) if finite.size else float("nan"),
            "maximum": float(np.max(finite)) if finite.size else float("nan"),
        }
    return output


def _regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth_flat = truth.reshape(-1)
    prediction_flat = prediction.reshape(-1)
    residual = prediction_flat - truth_flat
    rmse = float(np.sqrt(np.mean(residual**2)))
    true_rms = float(np.sqrt(np.mean(truth_flat**2)))
    centered_sum = float(np.sum((truth_flat - np.mean(truth_flat)) ** 2))
    return {
        "rmse": rmse,
        "nrmse": rmse / true_rms,
        "r2": 1.0 - float(np.sum(residual**2)) / centered_sum,
        "correlation": float(np.corrcoef(truth_flat, prediction_flat)[0, 1]),
    }


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_phase_derivative_plot(
    values: np.ndarray,
    truth: np.ndarray,
    predictions: np.ndarray,
    dt: float,
    output_path: Path,
) -> None:
    elapsed = np.arange(values.shape[1]) * dt
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    entries = ((2, r"$\partial \dot v/\partial c$"), (3, r"$\partial \dot v/\partial s$"))
    for axis, (column, label) in zip(axes, entries, strict=True):
        axis.plot(elapsed, truth[0, :, 1, column], color="black", linewidth=2.4, label="true")
        for run_number, prediction in enumerate(predictions):
            axis.plot(
                elapsed,
                prediction[0, :, 1, column],
                linewidth=0.9,
                alpha=0.35,
                label=f"seed {42 + run_number}" if run_number == 0 else None,
            )
        axis.plot(
            elapsed,
            np.mean(predictions[:, 0, :, 1, column], axis=0),
            color="tab:orange",
            linewidth=1.8,
            label="five-seed mean",
        )
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("elapsed time on clean held-out trajectory 0")
    figure.suptitle("Fourier forcing Jacobian recovery with known periodic phase")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_raw_derivative_plot(
    values: np.ndarray,
    truth: np.ndarray,
    predictions: np.ndarray,
    dt: float,
    output_path: Path,
) -> None:
    elapsed = np.arange(values.shape[1]) * dt
    figure, axis = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    axis.plot(elapsed, truth[0, :, 1, 2], color="black", linewidth=2.4, label="true")
    for prediction in predictions:
        axis.plot(elapsed, prediction[0, :, 1, 2], linewidth=0.9, alpha=0.35)
    axis.plot(
        elapsed,
        np.mean(predictions[:, 0, :, 1, 2], axis=0),
        color="tab:blue",
        linewidth=1.8,
        label="five-seed mean",
    )
    axis.set_xlabel("elapsed time on clean held-out trajectory 0")
    axis.set_ylabel(r"$\partial \dot v/\partial t$")
    axis.set_title("Matched raw-time control: Fourier forcing Jacobian recovery")
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_phase_circle_plot(
    equation: Any,
    models: list[torch.nn.Module],
    device: torch.device,
    output_path: Path,
) -> None:
    phase = np.linspace(0.0, 2.0 * np.pi, 361)
    states = np.column_stack(
        (np.zeros_like(phase), np.zeros_like(phase), np.cos(phase), np.sin(phase))
    )[np.newaxis, ...]
    truth = equation.jac(states, np.arange(states.shape[1]))
    predictions = np.stack([_predict(model, states, device) for model in models])
    figure, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    for row, column in enumerate((2, 3)):
        true_values = truth[0, :, 1, column]
        predicted_values = np.mean(predictions[:, 0, :, 1, column], axis=0)
        limit = max(np.max(np.abs(true_values)), np.max(np.abs(predicted_values)))
        norm = Normalize(vmin=-limit, vmax=limit)
        for axis, values, title in (
            (axes[row, 0], true_values, "true"),
            (axes[row, 1], predicted_values, "five-seed learned mean at x=v=0"),
        ):
            scatter = axis.scatter(
                np.cos(phase),
                np.sin(phase),
                c=values,
                s=18,
                cmap="coolwarm",
                norm=norm,
            )
            axis.set_aspect("equal")
            axis.set_xlabel("c")
            axis.set_ylabel("s")
            component = "c" if column == 2 else "s"
            axis.set_title(rf"{title}: $\partial \dot v/\partial {component}$")
            figure.colorbar(scatter, ax=axis, shrink=0.8)
    figure.suptitle("Forcing-related Jacobian components over the phase circle")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_learned_row_component_grid(
    truth: np.ndarray,
    predictions: np.ndarray,
    dt: float,
    column_labels: tuple[str, ...],
    points_per_period: int,
    title: str,
    output_path: Path,
) -> None:
    elapsed = np.arange(points_per_period) * dt
    figure, axes = plt.subplots(
        2,
        len(column_labels),
        figsize=(4.2 * len(column_labels), 7.2),
        sharex=True,
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.99,
        bottom=0.09,
        top=0.82,
        wspace=0.24,
        hspace=0.32,
    )
    row_labels = ("x", "v")
    for row, row_label in enumerate(row_labels):
        for column, column_label in enumerate(column_labels):
            axis = axes[row, column]
            true_values = truth[0, :points_per_period, row, column]
            seed_values = predictions[:, 0, :points_per_period, row, column]
            for run_number, values in enumerate(seed_values):
                axis.plot(
                    elapsed,
                    values,
                    linewidth=0.85,
                    alpha=0.35,
                    label=(
                        f"seed {42 + run_number}"
                        if row == 0 and column == 0
                        else None
                    ),
                )
            axis.plot(
                elapsed,
                np.mean(seed_values, axis=0),
                color="tab:orange",
                linewidth=1.8,
                label="five-seed mean" if row == 0 and column == 0 else None,
            )
            axis.plot(
                elapsed,
                true_values,
                color="black",
                linewidth=2.2,
                label="true" if row == 0 and column == 0 else None,
            )
            rmse = np.sqrt(np.mean((seed_values - true_values) ** 2, axis=(0, 1)))
            axis.set_title(
                rf"$\partial \dot{{{row_label}}}/\partial {column_label}$"
            )
            axis.text(
                0.98,
                0.95,
                f"ensemble RMSE {rmse:.3g}",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
            axis.grid(alpha=0.2)
            if column == 0:
                axis.set_ylabel("Jacobian value")
            if row == 1:
                axis.set_xlabel("elapsed time over one forcing period")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=7,
        fontsize=9,
    )
    figure.suptitle(title, y=0.975)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_comparison_plot(payload: dict[str, Any], output_path: Path) -> None:
    raw = payload["conditions"]["raw_time"]["summary"]
    phase = payload["conditions"]["periodic_phase"]["summary"]
    panels = (
        (
            "Physical trajectory R²",
            (("raw time", raw, "trajectory/physical_r2_score"),
             ("periodic phase", phase, "trajectory/physical_r2_score")),
        ),
        (
            "Physical block NRMSE",
            (("raw time", raw, "jacobian/physical_block_nrmse"),
             ("periodic phase", phase, "jacobian/physical_block_nrmse")),
        ),
        (
            "Learned rows NRMSE",
            (("raw time", raw, "jacobian/learnable_block_nrmse"),
             ("periodic phase", phase, "jacobian/learnable_block_nrmse")),
        ),
        (
            "Forcing derivative NRMSE",
            ((r"raw $J_{v,t}$", raw, "jacobian/forcing_entry_nrmse"),
             (r"phase $J_{v,c}$", phase, "jacobian/v_forcing_nrmse"),
             (r"phase $J_{v,s}$", phase, "jacobian/v_quadrature_nrmse")),
        ),
        (
            "Forcing derivative R²",
            ((r"raw $J_{v,t}$", raw, "jacobian/forcing_entry_r2"),
             (r"phase $J_{v,c}$", phase, "jacobian/v_forcing_r2"),
             (r"phase $J_{v,s}$", phase, "jacobian/v_quadrature_r2")),
        ),
        (
            "Forcing derivative correlation",
            ((r"raw $J_{v,t}$", raw, "jacobian/forcing_entry_correlation"),
             (r"phase $J_{v,c}$", phase, "jacobian/v_forcing_correlation"),
             (r"phase $J_{v,s}$", phase, "jacobian/v_quadrature_correlation")),
        ),
    )
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    colors = ("tab:blue", "tab:orange", "tab:green")
    for axis, (title, entries) in zip(axes.flat, panels, strict=True):
        means = [summary[metric]["mean"] for _, summary, metric in entries]
        errors = [summary[metric]["sample_sd"] for _, summary, metric in entries]
        positions = np.arange(len(entries))
        axis.bar(
            positions,
            means,
            yerr=errors,
            capsize=4,
            color=colors[: len(entries)],
        )
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set_xticks(
            positions,
            [label for label, _, _ in entries],
            rotation=15,
            ha="right",
        )
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(
        "Matched five-seed Fourier oscillator comparison (mean ± sample SD)"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "complete": False,
        "matched_control": "same Fourier-forced physical trajectories",
        "model_run_numbers": list(RUN_NUMBERS),
        "model_initialization_seeds": [42 + value for value in RUN_NUMBERS],
        "conditions": {},
        "runs": [],
    }
    csv_rows: list[dict[str, Any]] = []
    condition_values: dict[str, np.ndarray] = {}
    condition_truth: dict[str, np.ndarray] = {}
    condition_predictions: dict[str, np.ndarray] = {}
    condition_models: dict[str, list[torch.nn.Module]] = {}
    condition_equations: dict[str, Any] = {}
    condition_dt: dict[str, float] = {}

    for condition_name, specification in CONDITIONS.items():
        experiment = specification["experiment"]
        cfg_base = initialize_config(
            load_config(overrides=[f"+experiment={experiment}"])
        )
        equation, solution, dt = make_heldout_test_trajectories(
            cfg_base,
            save_dir=cfg_base.data.cache_dir,
            verbose=False,
            heldout_config=cfg_base.evaluation.test_conditions[CONDITION],
        )
        values = np.asarray(solution["values"])
        truth = np.asarray(equation.jac(values, np.arange(values.shape[1])))
        condition_values[condition_name] = values
        condition_truth[condition_name] = truth
        condition_equations[condition_name] = equation
        condition_dt[condition_name] = float(dt)
        metrics_for_condition = COMMON_METRICS + (
            RAW_METRICS if condition_name == "raw_time" else PHASE_METRICS
        )
        records = []
        predictions = []
        models = []
        for run_number in RUN_NUMBERS:
            run_root = OUTPUT_ROOT / specification["directory"] / f"seed_{run_number}"
            results_path = run_root / "results.json"
            result = json.loads(results_path.read_text(encoding="utf-8"))
            if result["wandb"]["project"] != PROJECT:
                raise RuntimeError(f"Unexpected W&B project in {results_path}")
            if result["experiment"].get("fourier_forcing") is None:
                raise RuntimeError(f"Missing Fourier metadata in {results_path}")
            metrics = {
                key: float(value)
                for key, value in result["conditions"][CONDITION].items()
            }
            missing = set(metrics_for_condition) - set(metrics)
            if missing:
                raise RuntimeError(
                    f"Run {condition_name}/{run_number} is missing metrics: {sorted(missing)}"
                )
            selected_metrics = {key: metrics[key] for key in metrics_for_condition}
            records.append(selected_metrics)
            csv_rows.append(
                {
                    "condition": condition_name,
                    "run_number": run_number,
                    "model_initialization_seed": 42 + run_number,
                    "wandb_run_id": result["wandb"]["run_id"],
                    **selected_metrics,
                }
            )
            cfg = initialize_config(
                load_config(
                    overrides=[
                        f"+experiment={experiment}",
                        f"training.run_number={run_number}",
                    ]
                )
            )
            seed_everything(int(cfg.data.flow.random_state + run_number))
            model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
            checkpoint_path = _checkpoint(run_root, result)
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.to(device).eval()
            predictions.append(_predict(model, values, device))
            models.append(model)
            payload["runs"].append(
                {
                    "condition": condition_name,
                    "run_number": run_number,
                    "model_initialization_seed": 42 + run_number,
                    "wandb_run_id": result["wandb"]["run_id"],
                    "results": str(results_path.relative_to(REPOSITORY_ROOT)),
                    "checkpoint": str(checkpoint_path.relative_to(REPOSITORY_ROOT)),
                    "resolved_config": str(
                        (run_root / "hydra/.hydra/config.yaml").relative_to(
                            REPOSITORY_ROOT
                        )
                    ),
                    "overrides": str(
                        (run_root / "hydra/.hydra/overrides.yaml").relative_to(
                            REPOSITORY_ROOT
                        )
                    ),
                }
            )
        condition_predictions[condition_name] = np.stack(predictions)
        condition_models[condition_name] = models
        payload["conditions"][condition_name] = {
            "label": specification["label"],
            "experiment_config": experiment,
            "summary": _summary(records),
        }

    raw_values = condition_values["raw_time"]
    phase_values = condition_values["periodic_phase"]
    if not np.array_equal(raw_values[..., :2], phase_values[..., :2]):
        raise RuntimeError("Matched raw-time and periodic-phase physical trajectories differ")
    expected_phase = np.stack(
        (
            np.cos(0.8 * raw_values[..., 2]),
            np.sin(0.8 * raw_values[..., 2]),
        ),
        axis=-1,
    )
    if not np.array_equal(phase_values[..., 2:], expected_phase):
        raise RuntimeError("Periodic-phase held-out coordinates are not the exact transform")

    phase_truth = condition_truth["periodic_phase"]
    phase_predictions = condition_predictions["periodic_phase"]
    c = phase_values[..., 2]
    s = phase_values[..., 3]
    true_tangent = -s * phase_truth[..., 1, 2] + c * phase_truth[..., 1, 3]
    true_radial = c * phase_truth[..., 1, 2] + s * phase_truth[..., 1, 3]
    geometry_records = []
    for run_number, prediction in zip(RUN_NUMBERS, phase_predictions, strict=True):
        predicted_tangent = -s * prediction[..., 1, 2] + c * prediction[..., 1, 3]
        predicted_radial = c * prediction[..., 1, 2] + s * prediction[..., 1, 3]
        record = {
            **{
                f"jacobian/phase_tangent_{key}": value
                for key, value in _regression_metrics(
                    true_tangent, predicted_tangent
                ).items()
            },
            **{
                f"jacobian/phase_radial_{key}": value
                for key, value in _regression_metrics(
                    true_radial, predicted_radial
                ).items()
            },
        }
        geometry_records.append(record)
        matching_rows = [
            row
            for row in csv_rows
            if row["condition"] == "periodic_phase"
            and row["run_number"] == run_number
        ]
        if len(matching_rows) != 1:
            raise RuntimeError(f"Could not identify phase CSV row {run_number}")
        matching_rows[0].update(record)
    payload["conditions"]["periodic_phase"]["phase_circle_geometry"] = {
        "description": (
            "Post-hoc decomposition of the learned (c,s) forcing gradient into "
            "the phase-circle tangent (-s,c) and radial (c,s) directions."
        ),
        "summary": _summary(geometry_records),
    }

    artifacts = {
        "phase_forcing_derivatives": OUTPUT_ROOT / "phase_forcing_derivatives.png",
        "raw_time_forcing_derivative": OUTPUT_ROOT / "raw_time_forcing_derivative.png",
        "phase_circle": OUTPUT_ROOT / "phase_circle_forcing_jacobian.png",
        "phase_learned_rows": OUTPUT_ROOT / "phase_learned_jacobian_components.png",
        "raw_time_learned_rows": OUTPUT_ROOT / "raw_time_learned_jacobian_components.png",
        "comparison": OUTPUT_ROOT / "matched_multiseed_comparison.png",
        "metrics_csv": OUTPUT_ROOT / "multiseed_metrics.csv",
        "comparison_json": OUTPUT_ROOT / "comparison.json",
    }
    _save_phase_derivative_plot(
        phase_values,
        condition_truth["periodic_phase"],
        condition_predictions["periodic_phase"],
        condition_dt["periodic_phase"],
        artifacts["phase_forcing_derivatives"],
    )
    _save_raw_derivative_plot(
        raw_values,
        condition_truth["raw_time"],
        condition_predictions["raw_time"],
        condition_dt["raw_time"],
        artifacts["raw_time_forcing_derivative"],
    )
    _save_phase_circle_plot(
        condition_equations["periodic_phase"],
        condition_models["periodic_phase"],
        device,
        artifacts["phase_circle"],
    )
    _save_learned_row_component_grid(
        condition_truth["periodic_phase"],
        condition_predictions["periodic_phase"],
        condition_dt["periodic_phase"],
        ("x", "v", "c", "s"),
        150,
        "Known periodic phase: all learned Jacobian components",
        artifacts["phase_learned_rows"],
    )
    _save_learned_row_component_grid(
        condition_truth["raw_time"],
        condition_predictions["raw_time"],
        condition_dt["raw_time"],
        ("x", "v", "t"),
        150,
        "Matched raw-time control: all learned Jacobian components",
        artifacts["raw_time_learned_rows"],
    )
    _save_comparison_plot(payload, artifacts["comparison"])
    _write_rows(artifacts["metrics_csv"], csv_rows)

    phase_equation = condition_equations["periodic_phase"]
    payload["forcing"] = {
        "omega_0": float(phase_equation.omega),
        "forcing_seed": int(phase_equation.forcing_seed),
        "harmonic_count": int(phase_equation.harmonic_count),
        "cosine_coefficients": phase_equation.cosine_coefficients.tolist(),
        "sine_coefficients": phase_equation.sine_coefficients.tolist(),
        "coefficient_scale": float(phase_equation.coefficient_scale),
        "target_rms": float(phase_equation.target_rms),
    }
    payload["matched_physical_max_abs_difference"] = float(
        np.max(np.abs(raw_values[..., :2] - phase_values[..., :2]))
    )
    payload["artifacts"] = {
        key: str(path.relative_to(REPOSITORY_ROOT)) for key, path in artifacts.items()
    }
    payload["complete"] = True
    _atomic_json(artifacts["comparison_json"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

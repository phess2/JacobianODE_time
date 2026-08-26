"""Collect the five-seed exact-unit-phase experiment and raw-time control."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-forced-phase-collect-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-forced-phase-collect-cache")

import matplotlib.pyplot as plt
import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.nonautonomous import (
    compute_augmented_jacobian_metrics,
    compute_explicit_forcing_jacobian_metrics,
    save_jacobian_entry_comparison,
)
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPOSITORY_ROOT / "outputs/linear_forced_oscillator/phase"
PHASE_CONFIG = "linear_forced_phase"
RAW_CONFIG = "linear_forced_phase_raw_time_control"
PROJECT = "JacobianODE-linear-forced-phase"
RUN_NUMBERS = tuple(range(5))
CONDITION = "clean_heldout"
STATE_LABELS = ("x", "v", "c", "s")
ENTRY_NAMES = {
    "x_x": (0, 0, 0.0),
    "x_v": (0, 1, 1.0),
    "x_c": (0, 2, 0.0),
    "x_s": (0, 3, 0.0),
    "v_x": (1, 0, -1.0),
    "v_v": (1, 1, -0.2),
    "v_c": (1, 2, 0.3),
    "v_s": (1, 3, 0.0),
}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _checkpoint(root: Path, result: dict[str, Any]) -> Path:
    candidates = sorted(
        root.glob(
            f"artifacts/{result['wandb']['project']}/{result['wandb']['run_id']}/"
            "checkpoints/epoch=*.ckpt"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one authoritative validation checkpoint under {root}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _predict(
    model: torch.nn.Module,
    values: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    dimension = values.shape[-1]
    flat = torch.as_tensor(
        values.reshape(-1, dimension),
        dtype=next(model.parameters()).dtype,
        device=device,
    )
    batches = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, flat.shape[0], batch_size):
            batches.append(model.get_pred_jacs(flat[start : start + batch_size]).cpu())
    return torch.cat(batches).numpy().reshape(
        *values.shape[:-1], dimension, dimension
    )


def _mean_sd(values: list[float]) -> dict[str, float]:
    samples = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(samples)),
        "sample_sd": float(np.std(samples, ddof=1)),
        "minimum": float(np.min(samples)),
        "maximum": float(np.max(samples)),
    }


def _load_predictions(
    experiment_config: str,
    root: Path,
    equation: Any,
    values: np.ndarray,
    dt: float,
    device: torch.device,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    predictions = []
    results = []
    manifest = []
    for run_number in RUN_NUMBERS:
        run_root = root / f"seed_{run_number}"
        results_path = run_root / "results.json"
        if not results_path.is_file():
            raise FileNotFoundError(f"Missing completed result: {results_path}")
        result = json.loads(results_path.read_text(encoding="utf-8"))
        if result["wandb"]["project"] != PROJECT:
            raise RuntimeError(f"Unexpected project in {results_path}")
        if int(result["experiment"]["run_number"]) != run_number:
            raise RuntimeError(f"Run-number mismatch in {results_path}")
        if set(result["conditions"]) != {CONDITION}:
            raise RuntimeError(f"Unexpected held-out conditions in {results_path}")
        checkpoint_path = _checkpoint(run_root, result)
        cfg = initialize_config(
            load_config(
                overrides=[
                    f"+experiment={experiment_config}",
                    f"training.run_number={run_number}",
                ]
            )
        )
        seed_everything(int(cfg.data.flow.random_state + run_number))
        model = make_model(cfg, dt, eq=equation, mu=0, sigma=1)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        predictions.append(_predict(model, values, device=device))
        results.append(result)
        manifest.append(
            {
                "run_number": run_number,
                "model_initialization_seed": int(
                    result["experiment"]["model_initialization_seed"]
                ),
                "wandb_run_id": result["wandb"]["run_id"],
                "results": str(results_path.relative_to(REPOSITORY_ROOT)),
                "checkpoint": str(checkpoint_path.relative_to(REPOSITORY_ROOT)),
            }
        )
        del model, checkpoint
    return np.stack(predictions), results, manifest


def _phase_rows(
    truth: np.ndarray,
    predictions: np.ndarray,
    results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    run_rows = []
    entry_rows = []
    per_entry_seed_values: dict[str, list[np.ndarray]] = {
        name: [] for name in ENTRY_NAMES
    }
    for run_number, (prediction, result) in enumerate(zip(predictions, results)):
        metrics = compute_explicit_forcing_jacobian_metrics(truth, prediction)
        condition_metrics = result["conditions"][CONDITION]
        row = {
            "run_number": run_number,
            "model_initialization_seed": int(
                result["experiment"]["model_initialization_seed"]
            ),
            "wandb_run_id": result["wandb"]["run_id"],
            "trajectory_physical_free_run_mse": float(
                condition_metrics["trajectory/physical_free_run_mse"]
            ),
            "trajectory_physical_r2": float(
                condition_metrics["trajectory/physical_r2_score"]
            ),
            "learned_rows_rmse": metrics["learnable_block_rmse"],
            "learned_rows_r2": metrics["learnable_block_r2"],
            "physical_block_rmse": metrics["physical_block_rmse"],
            "physical_block_r2": metrics["physical_block_r2"],
            "v_c_mean": metrics["v_forcing_pred_mean"],
            "v_c_point_sd": metrics["v_forcing_pred_std"],
            "v_c_bias": metrics["forcing_entry_bias"],
            "v_c_rmse": metrics["forcing_entry_rmse"],
            "v_c_relative_rmse": metrics["forcing_entry_rmse"] / 0.3,
            "v_s_mean": metrics["v_quadrature_pred_mean"],
            "v_s_point_sd": metrics["v_quadrature_pred_std"],
            "v_s_rms": metrics["v_quadrature_rmse"],
            "v_s_mean_abs": float(np.mean(np.abs(prediction[..., 1, 3]))),
            "fixed_rows_max_abs_error": metrics["fixed_rows_max_abs_error"],
            "fixed_rows_analytic_max_abs_difference": float(
                np.max(np.abs(prediction[..., 2:, :] - truth[..., 2:, :]))
            ),
        }
        for name, (entry_row, entry_column, target) in ENTRY_NAMES.items():
            estimates = prediction[..., entry_row, entry_column].reshape(-1)
            per_entry_seed_values[name].append(estimates)
            row[f"{name}_mean"] = float(np.mean(estimates))
            row[f"{name}_point_sd"] = float(np.std(estimates, ddof=1))
            row[f"{name}_rmse"] = float(
                np.sqrt(np.mean(np.square(estimates - target)))
            )
        run_rows.append(row)

    for name, (_, _, target) in ENTRY_NAMES.items():
        seed_values = per_entry_seed_values[name]
        all_values = np.concatenate(seed_values)
        seed_means = np.asarray([np.mean(values) for values in seed_values])
        seed_rmses = np.asarray(
            [np.sqrt(np.mean(np.square(values - target))) for values in seed_values]
        )
        entry_rows.append(
            {
                "entry": name,
                "target": target,
                "estimate_all_points_mean": float(np.mean(all_values)),
                "estimate_all_points_sample_sd": float(np.std(all_values, ddof=1)),
                "seed_mean": float(np.mean(seed_means)),
                "seed_mean_sample_sd": float(np.std(seed_means, ddof=1)),
                "rmse_mean": float(np.mean(seed_rmses)),
                "rmse_sample_sd": float(np.std(seed_rmses, ddof=1)),
            }
        )
    return run_rows, entry_rows


def _raw_rows(
    truth: np.ndarray,
    predictions: np.ndarray,
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for run_number, (prediction, result) in enumerate(zip(predictions, results)):
        metrics = compute_augmented_jacobian_metrics(truth, prediction)
        condition_metrics = result["conditions"][CONDITION]
        rows.append(
            {
                "run_number": run_number,
                "model_initialization_seed": int(
                    result["experiment"]["model_initialization_seed"]
                ),
                "wandb_run_id": result["wandb"]["run_id"],
                "trajectory_physical_free_run_mse": float(
                    condition_metrics["trajectory/physical_free_run_mse"]
                ),
                "trajectory_physical_r2": float(
                    condition_metrics["trajectory/physical_r2_score"]
                ),
                "learned_rows_rmse": metrics["learnable_block_rmse"],
                "learned_rows_r2": metrics["learnable_block_r2"],
                "physical_block_rmse": metrics["physical_block_rmse"],
                "physical_block_r2": metrics["physical_block_r2"],
                "external_entry_rmse": metrics["forcing_entry_rmse"],
                "external_entry_nrmse": metrics["forcing_entry_nrmse"],
                "external_entry_r2": metrics["forcing_entry_r2"],
                "external_entry_correlation": metrics["forcing_entry_correlation"],
                "external_entry_amplitude_ratio": metrics[
                    "forcing_entry_amplitude_ratio"
                ],
                "fixed_row_max_abs_error": metrics["final_row_max_abs"],
            }
        )
    return rows


def _save_phase_rows_plot(
    values: np.ndarray,
    truth: np.ndarray,
    predictions: np.ndarray,
    dt: float,
    output_path: Path,
) -> None:
    elapsed = np.arange(values.shape[1]) * dt
    figure, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, constrained_layout=True)
    for row in range(2):
        for column in range(4):
            axis = axes[row, column]
            estimates = predictions[..., row, column]
            axis.plot(elapsed, truth[0, :, row, column], color="black", linewidth=2, label="true")
            axis.plot(elapsed, np.mean(estimates[:, 0], axis=0), color="tab:orange", label="five-seed mean")
            axis.fill_between(
                elapsed,
                np.min(estimates[:, 0], axis=0),
                np.max(estimates[:, 0], axis=0),
                color="tab:orange",
                alpha=0.2,
                linewidth=0,
                label="five-seed range",
            )
            axis.set_title(
                rf"$\partial \dot{{{STATE_LABELS[row]}}}/\partial {STATE_LABELS[column]}$"
            )
            axis.grid(alpha=0.2)
            if column == 0:
                axis.set_ylabel("Jacobian value")
            if row == 1:
                axis.set_xlabel("elapsed sampled time")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(
        "Exact unit-circle phase: learned Jacobian rows over clean held-out time\n"
        "five model initializations; truth is constant"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_external_comparison(
    raw_values: np.ndarray,
    raw_truth: np.ndarray,
    raw_predictions: np.ndarray,
    phase_truth: np.ndarray,
    phase_predictions: np.ndarray,
    dt: float,
    output_path: Path,
) -> None:
    elapsed = np.arange(raw_values.shape[1]) * dt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    panels = (
        (raw_truth[..., 1, 2], raw_predictions[..., 1, 2], r"raw time: $\partial\dot v/\partial t$"),
        (phase_truth[..., 1, 2], phase_predictions[..., 1, 2], r"phase: $\partial\dot v/\partial c$"),
        (phase_truth[..., 1, 3], phase_predictions[..., 1, 3], r"phase: $\partial\dot v/\partial s$"),
    )
    for axis, (expected, estimates, title) in zip(axes, panels):
        axis.plot(elapsed, expected[0], color="black", linewidth=2, label="true")
        axis.plot(elapsed, np.mean(estimates[:, 0], axis=0), color="tab:orange", label="five-seed mean")
        axis.fill_between(
            elapsed,
            np.min(estimates[:, 0], axis=0),
            np.max(estimates[:, 0], axis=0),
            color="tab:orange",
            alpha=0.2,
            linewidth=0,
        )
        axis.set_title(title)
        axis.set_xlabel("elapsed sampled time")
        axis.set_ylabel("Jacobian value")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Matched raw-time versus exact circular-phase forcing recovery")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    phase_cfg = initialize_config(load_config(overrides=[f"+experiment={PHASE_CONFIG}"]))
    raw_cfg = initialize_config(load_config(overrides=[f"+experiment={RAW_CONFIG}"]))
    phase_condition = phase_cfg.evaluation.test_conditions[CONDITION]
    raw_condition = raw_cfg.evaluation.test_conditions[CONDITION]
    phase_eq, phase_solution, phase_dt = make_heldout_test_trajectories(
        phase_cfg,
        save_dir=phase_cfg.data.cache_dir,
        heldout_config=phase_condition,
        verbose=False,
    )
    raw_eq, raw_solution, raw_dt = make_heldout_test_trajectories(
        raw_cfg,
        save_dir=raw_cfg.data.cache_dir,
        heldout_config=raw_condition,
        verbose=False,
    )
    if not np.isclose(float(phase_dt), float(raw_dt)):
        raise RuntimeError("Held-out sample spacing differs between conditions")
    phase_values = np.asarray(phase_solution["values"])
    raw_values = np.asarray(raw_solution["values"])
    np.testing.assert_allclose(
        phase_values[..., :2],
        raw_values[..., :2],
        rtol=0.0,
        atol=1.0e-12,
    )
    circle_error = float(
        np.max(np.abs(np.sum(np.square(phase_values[..., 2:]), axis=-1) - 1.0))
    )
    if circle_error > 4.0 * np.finfo(np.float64).eps:
        raise RuntimeError("Held-out phase coordinates left the unit circle")
    phase_truth = np.asarray(phase_eq.jac(phase_values, np.arange(phase_values.shape[1])))
    raw_truth = np.asarray(raw_eq.jac(raw_values, np.arange(raw_values.shape[1])))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    phase_predictions, phase_results, phase_manifest = _load_predictions(
        PHASE_CONFIG, OUTPUT_ROOT, phase_eq, phase_values, float(phase_dt), device
    )
    raw_predictions, raw_results, raw_manifest = _load_predictions(
        RAW_CONFIG, OUTPUT_ROOT / "raw_time", raw_eq, raw_values, float(raw_dt), device
    )
    phase_rows, entry_rows = _phase_rows(phase_truth, phase_predictions, phase_results)
    raw_rows = _raw_rows(raw_truth, raw_predictions, raw_results)

    phase_metrics_path = OUTPUT_ROOT / "phase_per_run_metrics.csv"
    raw_metrics_path = OUTPUT_ROOT / "raw_time_per_run_metrics.csv"
    entry_metrics_path = OUTPUT_ROOT / "phase_entry_metrics.csv"
    comparison_path = OUTPUT_ROOT / "comparison.csv"
    _write_csv(phase_metrics_path, phase_rows)
    _write_csv(raw_metrics_path, raw_rows)
    _write_csv(entry_metrics_path, entry_rows)

    comparison_metrics = (
        ("trajectory_physical_free_run_mse", "trajectory_physical_free_run_mse"),
        ("trajectory_physical_r2", "trajectory_physical_r2"),
        ("learned_rows_rmse", "learned_rows_rmse"),
        ("learned_rows_r2", "learned_rows_r2"),
        ("physical_block_rmse", "physical_block_rmse"),
        ("physical_block_r2", "physical_block_r2"),
        ("external_entry_nrmse", "v_c_relative_rmse"),
    )
    comparison_rows = []
    comparison_summary = {}
    for label, phase_key in comparison_metrics:
        raw_key = label
        raw_summary = _mean_sd([float(row[raw_key]) for row in raw_rows])
        phase_summary = _mean_sd([float(row[phase_key]) for row in phase_rows])
        comparison_rows.append(
            {
                "metric": label,
                "raw_time_mean": raw_summary["mean"],
                "raw_time_sample_sd": raw_summary["sample_sd"],
                "phase_mean": phase_summary["mean"],
                "phase_sample_sd": phase_summary["sample_sd"],
            }
        )
        comparison_summary[label] = {"raw_time": raw_summary, "phase": phase_summary}
    _write_csv(comparison_path, comparison_rows)

    phase_plot = OUTPUT_ROOT / "learned_phase_rows_ensemble.png"
    full_plot = OUTPUT_ROOT / "phase_jacobian_entries_ensemble.png"
    external_plot = OUTPUT_ROOT / "external_input_comparison.png"
    _save_phase_rows_plot(
        phase_values, phase_truth, phase_predictions, float(phase_dt), phase_plot
    )
    save_jacobian_entry_comparison(
        phase_values,
        phase_truth,
        phase_predictions,
        full_plot,
        title=(
            "Exact unit-circle phase: analytical versus estimated Jacobian\n"
            "clean seed-43 held-out trajectories; five model initializations"
        ),
        state_labels=STATE_LABELS,
        horizontal_values=np.arange(phase_values.shape[1]) * float(phase_dt),
        horizontal_label="elapsed sampled time",
        shared_y_axis=True,
    )
    _save_external_comparison(
        raw_values,
        raw_truth,
        raw_predictions,
        phase_truth,
        phase_predictions,
        float(phase_dt),
        external_plot,
    )

    v_c_all = phase_predictions[..., 1, 2].reshape(-1)
    v_s_all = phase_predictions[..., 1, 3].reshape(-1)
    summary = {
        "schema_version": 1,
        "complete": True,
        "run_numbers": list(RUN_NUMBERS),
        "model_initialization_seeds": [42 + run for run in RUN_NUMBERS],
        "condition": "clean seed-43 held-out trajectories",
        "heldout_physical_max_abs_difference": float(
            np.max(np.abs(phase_values[..., :2] - raw_values[..., :2]))
        ),
        "heldout_circle_max_abs_error": circle_error,
        "phase": {
            "runs": phase_manifest,
            "metrics": {
                key: _mean_sd([float(row[key]) for row in phase_rows])
                for key in (
                    "trajectory_physical_free_run_mse",
                    "trajectory_physical_r2",
                    "learned_rows_rmse",
                    "learned_rows_r2",
                    "physical_block_rmse",
                    "physical_block_r2",
                    "v_c_bias",
                    "v_c_rmse",
                    "v_c_relative_rmse",
                    "v_s_rms",
                    "v_s_mean_abs",
                    "fixed_rows_max_abs_error",
                    "fixed_rows_analytic_max_abs_difference",
                )
            },
            "v_c_all_test_points_and_seeds": {
                "target": 0.3,
                "mean": float(np.mean(v_c_all)),
                "sample_sd": float(np.std(v_c_all, ddof=1)),
                "bias": float(np.mean(v_c_all - 0.3)),
                "rmse": float(np.sqrt(np.mean(np.square(v_c_all - 0.3)))),
            },
            "v_s_all_test_points_and_seeds": {
                "target": 0.0,
                "mean": float(np.mean(v_s_all)),
                "sample_sd": float(np.std(v_s_all, ddof=1)),
                "mean_abs": float(np.mean(np.abs(v_s_all))),
                "rms": float(np.sqrt(np.mean(np.square(v_s_all)))),
            },
            "entries": {row["entry"]: row for row in entry_rows},
        },
        "raw_time": {
            "runs": raw_manifest,
            "metrics": {
                key: _mean_sd([float(row[key]) for row in raw_rows])
                for key in (
                    "trajectory_physical_free_run_mse",
                    "trajectory_physical_r2",
                    "learned_rows_rmse",
                    "learned_rows_r2",
                    "physical_block_rmse",
                    "physical_block_r2",
                    "external_entry_rmse",
                    "external_entry_nrmse",
                    "external_entry_r2",
                    "external_entry_correlation",
                    "external_entry_amplitude_ratio",
                    "fixed_row_max_abs_error",
                )
            },
        },
        "comparison": comparison_summary,
        "artifacts": {
            "phase_per_run_metrics": str(phase_metrics_path.relative_to(REPOSITORY_ROOT)),
            "raw_time_per_run_metrics": str(raw_metrics_path.relative_to(REPOSITORY_ROOT)),
            "phase_entry_metrics": str(entry_metrics_path.relative_to(REPOSITORY_ROOT)),
            "comparison": str(comparison_path.relative_to(REPOSITORY_ROOT)),
            "learned_phase_rows_plot": str(phase_plot.relative_to(REPOSITORY_ROOT)),
            "full_phase_jacobian_plot": str(full_plot.relative_to(REPOSITORY_ROOT)),
            "external_input_comparison_plot": str(external_plot.relative_to(REPOSITORY_ROOT)),
        },
    }
    summary_path = OUTPUT_ROOT / "summary.json"
    _atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

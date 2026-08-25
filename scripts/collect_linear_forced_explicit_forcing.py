"""Collect and plot the five-seed explicit-forcing linear-oscillator run."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-explicit-forcing-collect-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-explicit-forcing-collect-cache")

import matplotlib.pyplot as plt
import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.nonautonomous import save_jacobian_entry_comparison
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPOSITORY_ROOT / "outputs/linear_forced_oscillator/explicit_forcing"
EXPERIMENT_CONFIG = "linear_forced_explicit_forcing"
PROJECT = "JacobianODE-linear-forced-explicit-input"
RUN_NUMBERS = tuple(range(5))
EXPECTED_LAMBDA = 1.0e-4
CONDITION = "clean_heldout"
STATE_LABELS = ("x", "v", "u", "q")

SUMMARY_METRICS = (
    "trajectory/physical_free_run_mse",
    "trajectory/physical_one_step_mse",
    "trajectory/physical_r2_score",
    "jacobian/full_nrmse",
    "jacobian/full_r2",
    "jacobian/physical_block_nrmse",
    "jacobian/physical_block_r2",
    "jacobian/learnable_block_nrmse",
    "jacobian/learnable_block_r2",
    "jacobian/forcing_column_nrmse",
    "jacobian/forcing_entry_rmse",
    "jacobian/forcing_entry_pred_mean",
    "jacobian/forcing_entry_bias",
    "jacobian/v_x_rmse",
    "jacobian/v_v_rmse",
    "jacobian/fixed_rows_max_abs_error",
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _checkpoint(root: Path, result: dict[str, Any]) -> Path:
    candidates = sorted(
        root.glob(
            f"artifacts/{result['wandb']['project']}/{result['wandb']['run_id']}/"
            "checkpoints/epoch=*.ckpt"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one authoritative mean-validation checkpoint under {root}; "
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


def _save_learned_rows_plot(
    values: np.ndarray,
    truth: np.ndarray,
    predictions: np.ndarray,
    output_path: Path,
    *,
    dt: float,
) -> None:
    """Plot the two learned physical rows; omit the structurally fixed rows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    elapsed = np.arange(values.shape[1]) * dt
    figure, axes = plt.subplots(
        2,
        4,
        figsize=(16, 7),
        sharex=True,
        constrained_layout=True,
    )
    for row in range(2):
        for column in range(4):
            axis = axes[row, column]
            expected = truth[..., row, column]
            estimates = predictions[..., row, column]
            estimate_mean = np.mean(estimates, axis=0)
            axis.plot(
                elapsed,
                expected[0],
                color="black",
                linewidth=2.0,
                label="analytical",
            )
            axis.plot(
                elapsed,
                estimate_mean[0],
                color="tab:orange",
                linewidth=1.4,
                label="five-seed mean",
            )
            axis.fill_between(
                elapsed,
                np.min(estimates[:, 0], axis=0),
                np.max(estimates[:, 0], axis=0),
                color="tab:orange",
                alpha=0.2,
                linewidth=0,
                label="five-seed range",
            )
            per_seed_rmse = np.sqrt(
                np.mean(
                    np.square(estimates - expected[np.newaxis, ...]),
                    axis=(1, 2),
                )
            )
            axis.text(
                0.02,
                0.96,
                f"RMSE={np.mean(per_seed_rmse):.3g}±"
                f"{np.std(per_seed_rmse, ddof=1):.2g}",
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
            axis.set_title(
                rf"$\partial f_{{{STATE_LABELS[row]}}}/"
                rf"\partial {STATE_LABELS[column]}$"
            )
            axis.grid(alpha=0.2)
            if column == 0:
                axis.set_ylabel("Jacobian value")
            if row == 1:
                axis.set_xlabel("elapsed sampled time")
    axes[0, 0].legend(loc="best", fontsize=8)
    figure.suptitle(
        "Linear oscillator with explicit forcing: learned physical Jacobian rows\n"
        "clean seed-43 held-out trajectories; five model initializations"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    cfg_base = initialize_config(
        load_config(overrides=[f"+experiment={EXPERIMENT_CONFIG}"])
    )
    condition_cfg = cfg_base.evaluation.test_conditions[CONDITION]
    equation, solution, dt = make_heldout_test_trajectories(
        cfg_base,
        save_dir=cfg_base.data.cache_dir,
        heldout_config=condition_cfg,
        verbose=False,
    )
    values = np.asarray(solution["values"])
    truth = np.asarray(
        equation.jac(values, np.arange(values.shape[1]))
    )

    rows: list[dict[str, Any]] = []
    predictions = []
    run_manifest = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run_number in RUN_NUMBERS:
        run_root = OUTPUT_ROOT / f"seed_{run_number}"
        results_path = run_root / "results.json"
        if not results_path.is_file():
            raise FileNotFoundError(f"Missing completed result: {results_path}")
        result = json.loads(results_path.read_text(encoding="utf-8"))
        experiment = result["experiment"]
        if result["wandb"]["project"] != PROJECT:
            raise RuntimeError(f"Run {run_number} used an unexpected W&B project")
        if int(experiment["run_number"]) != run_number:
            raise RuntimeError(f"Run-number mismatch for seed directory {run_number}")
        if not np.isclose(float(experiment["lambda_loop"]), EXPECTED_LAMBDA):
            raise RuntimeError(f"Run {run_number} used an unexpected loop-loss weight")
        if set(result["conditions"]) != {CONDITION}:
            raise RuntimeError(f"Run {run_number} has unexpected held-out conditions")
        metrics = {
            key: float(value)
            for key, value in result["conditions"][CONDITION].items()
        }
        missing = set(SUMMARY_METRICS) - set(metrics)
        if missing:
            raise RuntimeError(f"Run {run_number} is missing metrics: {sorted(missing)}")

        checkpoint_path = _checkpoint(run_root, result)
        cfg = initialize_config(
            load_config(
                overrides=[
                    f"+experiment={EXPERIMENT_CONFIG}",
                    f"training.run_number={run_number}",
                ]
            )
        )
        seed_everything(int(cfg.data.flow.random_state + run_number))
        model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        predictions.append(_predict(model, values, device=device))

        row = {
            "run_number": run_number,
            "model_initialization_seed": int(experiment["model_initialization_seed"]),
            "lambda_loop": float(experiment["lambda_loop"]),
            "wandb_run_id": result["wandb"]["run_id"],
        }
        row.update(metrics)
        rows.append(row)
        run_manifest.append(
            {
                "run_number": run_number,
                "wandb_run_id": result["wandb"]["run_id"],
                "wandb_run_name": result["wandb"]["run_name"],
                "results": str(results_path.relative_to(REPOSITORY_ROOT)),
                "checkpoint": str(checkpoint_path.relative_to(REPOSITORY_ROOT)),
            }
        )
        del model, checkpoint

    prediction_array = np.stack(predictions)
    learned_plot = OUTPUT_ROOT / "learned_physical_rows_ensemble.png"
    full_plot = OUTPUT_ROOT / "jacobian_entries_ensemble.png"
    _save_learned_rows_plot(values, truth, prediction_array, learned_plot, dt=float(dt))
    save_jacobian_entry_comparison(
        values,
        truth,
        prediction_array,
        full_plot,
        title=(
            "Linear oscillator with explicit forcing: analytical vs estimated Jacobian\n"
            "clean seed-43 held-out trajectories; five model initializations"
        ),
        state_labels=STATE_LABELS,
        horizontal_values=np.arange(values.shape[1]) * float(dt),
        horizontal_label="elapsed sampled time",
    )

    summary_rows = []
    summary = {}
    for metric in SUMMARY_METRICS:
        samples = np.asarray([row[metric] for row in rows], dtype=float)
        record = {
            "metric": metric,
            "mean": float(np.mean(samples)),
            "sample_sd": float(np.std(samples, ddof=1)),
            "minimum": float(np.min(samples)),
            "maximum": float(np.max(samples)),
        }
        summary_rows.append(record)
        summary[metric] = record

    metrics_csv = OUTPUT_ROOT / "metrics.csv"
    summary_csv = OUTPUT_ROOT / "summary_metrics.csv"
    manifest_path = OUTPUT_ROOT / "manifest.json"
    _write_csv(metrics_csv, rows)
    _write_csv(summary_csv, summary_rows)
    manifest = {
        "schema_version": 1,
        "complete": True,
        "experiment_config": EXPERIMENT_CONFIG,
        "wandb_project": PROJECT,
        "condition": "clean seed-43 held-out trajectories",
        "run_count": len(rows),
        "loop_closure_weight": EXPECTED_LAMBDA,
        "runs": run_manifest,
        "summary": summary,
        "artifacts": {
            "metrics_csv": str(metrics_csv.relative_to(REPOSITORY_ROOT)),
            "summary_csv": str(summary_csv.relative_to(REPOSITORY_ROOT)),
            "learned_rows_plot": str(learned_plot.relative_to(REPOSITORY_ROOT)),
            "full_jacobian_plot": str(full_plot.relative_to(REPOSITORY_ROOT)),
        },
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

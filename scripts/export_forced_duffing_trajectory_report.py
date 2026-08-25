"""Export trajectory metrics and long-rollout plots for final Duffing runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-duffing-trajectory-report-mpl")

import matplotlib.pyplot as plt
import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.forced_duffing_diagnostics import (
    CONDITION_NAMES,
    NOISE_LEVELS,
    RUN_NUMBERS,
    discover_final_checkpoints,
)
from JacobianODE.jacobians.training import make_model


PHYSICAL_MSE = "trajectory/physical_free_run_mse"
PHYSICAL_R2 = "trajectory/physical_r2_score"


def _read_final_results(root: Path) -> list[dict[str, Any]]:
    """Read and validate the 15 official per-run result records."""
    records = []
    for noise in NOISE_LEVELS:
        for run_number in RUN_NUMBERS:
            path = root / f"noise_{noise}" / f"seed_{run_number}" / "results.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            experiment = payload["experiment"]
            if float(experiment["observation_noise"]) != noise:
                raise ValueError(f"Noise mismatch in {path}")
            if int(experiment["run_number"]) != run_number:
                raise ValueError(f"Run-number mismatch in {path}")
            if set(payload["conditions"]) != set(CONDITION_NAMES):
                raise ValueError(f"Condition mismatch in {path}")
            records.append(payload)
    return records


def _metric_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make one concise trajectory-metric row per official model."""
    rows = []
    for payload in records:
        experiment = payload["experiment"]
        ordinary = payload["conditions"]["ordinary_heldout"]
        phase = payload["conditions"]["heldout_phase"]
        rows.append(
            {
                "observation_noise": float(experiment["observation_noise"]),
                "run_number": int(experiment["run_number"]),
                "model_initialization_seed": int(experiment["model_initialization_seed"]),
                "lambda_loop": float(experiment["lambda_loop"]),
                "ordinary_physical_free_run_mse": float(ordinary[PHYSICAL_MSE]),
                "ordinary_physical_r2": float(ordinary[PHYSICAL_R2]),
                "heldout_phase_physical_free_run_mse": float(phase[PHYSICAL_MSE]),
                "heldout_phase_physical_r2": float(phase[PHYSICAL_R2]),
                "mean_physical_free_run_mse": float(
                    (ordinary[PHYSICAL_MSE] + phase[PHYSICAL_MSE]) / 2.0
                ),
                "mean_physical_r2": float(
                    (ordinary[PHYSICAL_R2] + phase[PHYSICAL_R2]) / 2.0
                ),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Forced-Duffing trajectory metrics",
        "",
        (
            "Official clean seed-43 evaluation. Metrics are for the physical state "
            "`(x, v)` over the 10 forecast points following the configured 15-point "
            "warm-up. Lower MSE and higher R2 are better."
        ),
        "",
        "| Noise | Run | Init seed | Ordinary MSE | Ordinary R2 | Phase MSE | Phase R2 | Mean MSE | Mean R2 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {observation_noise:.2f} | {run_number:d} | {model_initialization_seed:d} "
            "| {ordinary_physical_free_run_mse:.6f} | {ordinary_physical_r2:.6f} "
            "| {heldout_phase_physical_free_run_mse:.6f} "
            "| {heldout_phase_physical_r2:.6f} | {mean_physical_free_run_mse:.6f} "
            "| {mean_physical_r2:.6f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Across-seed summary",
            "",
            "| Noise | Mean MSE ± SD | Mean R2 ± SD |",
            "|---:|---:|---:|",
        ]
    )
    for noise in NOISE_LEVELS:
        group = [row for row in rows if row["observation_noise"] == noise]
        mse = np.asarray([row["mean_physical_free_run_mse"] for row in group])
        r2 = np.asarray([row["mean_physical_r2"] for row in group])
        lines.append(
            f"| {noise:.2f} | {mse.mean():.6f} ± {mse.std(ddof=1):.6f} "
            f"| {r2.mean():.6f} ± {r2.std(ddof=1):.6f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _best_runs(rows: list[dict[str, Any]]) -> dict[float, int]:
    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["observation_noise"]].append(row)
    return {
        noise: int(min(group, key=lambda row: row["mean_physical_free_run_mse"])["run_number"])
        for noise, group in grouped.items()
    }


def _physical_metrics(truth: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    error = truth - prediction
    mse = float(np.mean(np.square(error)))
    centered = truth - np.mean(truth)
    r2 = float(1.0 - np.sum(np.square(error)) / np.sum(np.square(centered)))
    return mse, r2


def _predict_rollout(
    *,
    cfg: Any,
    equation: Any,
    dt: float,
    checkpoint_path: Path,
    trajectory: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Predict one free-running trajectory using the official model settings."""
    seed_everything(int(cfg.data.flow.random_state + cfg.training.run_number))
    model = make_model(cfg, dt, eq=equation, mu=0, sigma=1)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    dtype = next(model.parameters()).dtype
    batch = torch.as_tensor(trajectory[None], dtype=dtype, device=device)
    with torch.inference_mode():
        result = model.trajectory_model_step(
            batch,
            all_metrics=False,
            alpha_teacher_forcing=0,
            obs_noise_scale=0,
        )
    prediction = result["outputs"][0].detach().cpu().numpy()
    if not np.all(np.isfinite(prediction)):
        raise RuntimeError(f"Non-finite rollout from {checkpoint_path}")
    return prediction


def _export_long_rollouts(
    *,
    final_root: Path,
    output_root: Path,
    rows: list[dict[str, Any]],
    forecast_points: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Plot a one-trajectory rollout for the best official run at each noise level."""
    base_cfg = initialize_config(load_config(overrides=["+experiment=forced_duffing_final"]))
    init_points = int(base_cfg.training.lightning.jacobianODEint_kwargs.traj_init_steps)
    checkpoints = discover_final_checkpoints(final_root)
    selected_runs = _best_runs(rows)

    condition_data = {}
    for condition_name in CONDITION_NAMES:
        condition_cfg = base_cfg.evaluation.test_conditions[condition_name]
        equation, solution, dt = make_heldout_test_trajectories(
            base_cfg,
            save_dir=base_cfg.data.cache_dir,
            heldout_config=condition_cfg,
            verbose=False,
        )
        values = np.asarray(solution["values"], dtype=np.float32)
        required = init_points + forecast_points
        if values.shape[1] < required:
            raise ValueError(
                f"Requested {required} points but {condition_name} has {values.shape[1]}"
            )
        condition_data[condition_name] = (equation, float(dt), values[0, :required])

    figure, axes = plt.subplots(
        len(CONDITION_NAMES) * 2,
        len(NOISE_LEVELS),
        figsize=(14, 10),
        sharex="col",
        squeeze=False,
    )
    rollout_rows = []
    colors = {0.01: "#0072B2", 0.05: "#E69F00", 0.1: "#D55E00"}
    for column, noise in enumerate(NOISE_LEVELS):
        run_number = selected_runs[noise]
        selected_row = next(
            row
            for row in rows
            if row["observation_noise"] == noise and row["run_number"] == run_number
        )
        cfg = initialize_config(
            load_config(
                overrides=[
                    "+experiment=forced_duffing_final",
                    f"data.postprocessing.obs_noise={noise}",
                    f"training.run_number={run_number}",
                    f"training.lightning.loop_closure_weight={selected_row['lambda_loop']}",
                ]
            )
        )
        for condition_index, condition_name in enumerate(CONDITION_NAMES):
            equation, dt, truth = condition_data[condition_name]
            prediction = _predict_rollout(
                cfg=cfg,
                equation=equation,
                dt=dt,
                checkpoint_path=checkpoints[(noise, run_number)],
                trajectory=truth,
                device=device,
            )
            forecast_slice = slice(init_points, None)
            mse, r2 = _physical_metrics(
                truth[forecast_slice, :2], prediction[forecast_slice, :2]
            )
            rollout_rows.append(
                {
                    "observation_noise": noise,
                    "run_number": run_number,
                    "model_initialization_seed": int(cfg.data.flow.random_state + run_number),
                    "test_condition": condition_name,
                    "trajectory_id": 0,
                    "warmup_points": init_points,
                    "forecast_points": forecast_points,
                    "forecast_periods": forecast_points / float(cfg.data.trajectory_params.pts_per_period),
                    "physical_mse": mse,
                    "physical_r2": r2,
                }
            )
            elapsed = truth[:, 2] - truth[0, 2]
            for variable_index, variable_name in enumerate(("x", "v")):
                axis = axes[condition_index * 2 + variable_index, column]
                axis.plot(elapsed, truth[:, variable_index], color="black", lw=1.8, label="true")
                axis.plot(
                    elapsed,
                    prediction[:, variable_index],
                    color=colors[noise],
                    lw=1.4,
                    ls="--",
                    label="predicted",
                )
                axis.axvline(elapsed[init_points - 1], color="0.55", lw=1, ls=":")
                if condition_index == 0 and variable_index == 0:
                    axis.set_title(
                        f"noise={noise:g}, run={run_number}, seed={42 + run_number}\n"
                        f"ordinary: MSE={mse:.3g}, R²={r2:.3f}"
                    )
                if condition_index == 1 and variable_index == 0:
                    axis.text(
                        0.98,
                        0.96,
                        f"MSE={mse:.3g}, R²={r2:.3f}",
                        transform=axis.transAxes,
                        ha="right",
                        va="top",
                        fontsize=9,
                    )
                if column == 0:
                    short_condition = "ordinary" if condition_name == "ordinary_heldout" else "held-out phase"
                    axis.set_ylabel(f"{short_condition}: {variable_name}")
                if condition_index == len(CONDITION_NAMES) - 1 and variable_index == 1:
                    axis.set_xlabel("elapsed time")
                if column == 0 and condition_index == 0 and variable_index == 0:
                    axis.legend(frameon=False, ncol=2, loc="best")
    figure.suptitle(
        "Forced Duffing: true vs predicted free runs\n"
        f"15-point warm-up (left of dotted line), then {forecast_points} points "
        f"({forecast_points / float(base_cfg.data.trajectory_params.pts_per_period):g} forcing period)"
    )
    figure.tight_layout()
    plot_path = output_root / "long_rollout_best_per_noise.png"
    figure.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    _write_csv(output_root / "long_rollout_best_per_noise.csv", rollout_rows)
    return rollout_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/nonautonomous_duffing/final")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/nonautonomous_duffing/final/trajectory_report"),
    )
    parser.add_argument("--forecast-points", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--skip-rollouts", action="store_true")
    args = parser.parse_args()
    if args.forecast_points <= 0:
        parser.error("--forecast-points must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    records = _read_final_results(args.root)
    rows = _metric_rows(records)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "official_trajectory_metrics.csv", rows)
    _write_markdown(args.output / "official_trajectory_metrics.md", rows)
    rollout_rows = []
    if not args.skip_rollouts:
        rollout_rows = _export_long_rollouts(
            final_root=args.root,
            output_root=args.output,
            rows=rows,
            forecast_points=args.forecast_points,
            device=torch.device(args.device),
        )
    print(
        json.dumps(
            {
                "official_model_count": len(rows),
                "output": str(args.output),
                "long_rollout_count": len(rollout_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

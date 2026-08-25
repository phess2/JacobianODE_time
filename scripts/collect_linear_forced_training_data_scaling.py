"""Collect the completed passive-data scaling sweep and plot its summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


SCALES = (1, 2, 3, 5, 10, 20)
SEEDS = (0, 1, 2)
ROOT = Path("outputs/linear_forced_oscillator/training_data_scaling")

PRIMARY = {
    "physical_jacobian_rmse": "jacobian/physical_block_rmse",
    "time_column_rmse": "jacobian/time_column_rmse",
    "trajectory_mse": "trajectory/physical_free_run_mse",
    "trajectory_r2": "trajectory/physical_r2_score",
    "full_jacobian_rmse": "jacobian/full_rmse",
    "full_jacobian_r2": "jacobian/full_r2",
    "physical_jacobian_r2": "jacobian/physical_block_r2",
    "time_column_r2": "jacobian/time_column_r2",
}
COMPONENTS = {
    "dxdot_dx": "jacobian/x_x_rmse",
    "dxdot_dv": "jacobian/x_v_rmse",
    "dxdot_dt": "jacobian/x_time_rmse",
    "dvdot_dx": "jacobian/v_x_rmse",
    "dvdot_dv": "jacobian/v_v_rmse",
    "dvdot_dt": "jacobian/forcing_entry_rmse",
}


def _load_runs() -> list[dict[str, Any]]:
    rows = []
    missing = []
    for scale in SCALES:
        for seed in SEEDS:
            path = ROOT / f"scale_{scale}x" / f"seed_{seed}" / "results.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            payload = json.loads(path.read_text())
            metrics = payload["conditions"]["clean_heldout"]
            exposure = payload["training_exposure"]
            row: dict[str, Any] = {
                "scale_multiplier": scale,
                "run_number": seed,
                "model_seed": payload["experiment"]["model_initialization_seed"],
                "wandb_run_id": payload["wandb"]["run_id"],
                "result_path": str(path),
            }
            row.update(exposure)
            row.update({name: metrics[key] for name, key in PRIMARY.items()})
            for name, key in COMPONENTS.items():
                row[f"{name}_rmse"] = metrics[key]
                metric_prefix = key.removesuffix("_rmse")
                row[f"{name}_r2"] = metrics.get(f"{metric_prefix}_r2")
            rows.append(row)
    if missing:
        raise RuntimeError("Missing completed runs:\n" + "\n".join(missing))
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean_sd(rows: list[dict[str, Any]], key: str) -> tuple[float, float]:
    values = np.asarray([float(row[key]) for row in rows])
    return float(np.mean(values)), float(np.std(values, ddof=1))


def _plot_seed_summary(
    axis: plt.Axes,
    rows: list[dict[str, Any]],
    key: str,
    ylabel: str,
) -> None:
    means = []
    errors = []
    for scale in SCALES:
        selected = [row for row in rows if row["scale_multiplier"] == scale]
        values = np.asarray([float(row[key]) for row in selected])
        axis.scatter(
            np.full(values.shape, scale), values, color="#4477AA", alpha=0.55, s=24
        )
        means.append(float(np.mean(values)))
        errors.append(float(np.std(values, ddof=1)))
    axis.errorbar(
        SCALES,
        means,
        yerr=errors,
        color="#111111",
        marker="o",
        linewidth=1.7,
        capsize=3,
        label="mean ± SD",
    )
    axis.set_ylabel(ylabel)
    axis.set_xticks(SCALES)
    if all(value > 0.0 for value in means):
        axis.set_yscale("log")
    axis.grid(alpha=0.2)


def main() -> None:
    rows = _load_runs()
    ROOT.mkdir(parents=True, exist_ok=True)
    _write_csv(ROOT / "per_run_metrics.csv", rows)

    summaries = []
    for scale in SCALES:
        selected = [row for row in rows if row["scale_multiplier"] == scale]
        summary: dict[str, Any] = {
            "scale_multiplier": scale,
            "training_trajectories": selected[0]["training_trajectories"],
            "raw_training_points": selected[0]["raw_training_points"],
            "available_training_windows": selected[0]["available_training_windows"],
            "available_training_batches": selected[0]["available_training_batches"],
        }
        for key in (
            "optimizer_steps",
            "batches_seen",
            "examples_seen",
            "epochs_completed",
            "physical_jacobian_rmse",
            "time_column_rmse",
            "trajectory_mse",
            "trajectory_r2",
            "full_jacobian_rmse",
        ):
            mean, sd = _mean_sd(selected, key)
            summary[f"{key}_mean"] = mean
            summary[f"{key}_sd"] = sd
        summaries.append(summary)
    _write_csv(ROOT / "summary_by_scale.csv", summaries)

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    _plot_seed_summary(
        axes[0, 0], rows, "physical_jacobian_rmse", "Physical 2×2 Jacobian RMSE"
    )
    _plot_seed_summary(
        axes[0, 1], rows, "time_column_rmse", "Time/forcing-column RMSE"
    )
    _plot_seed_summary(
        axes[1, 0], rows, "trajectory_mse", "Physical trajectory MSE"
    )

    component_colors = plt.get_cmap("tab10").colors
    for color, (label, _) in zip(component_colors, COMPONENTS.items()):
        means = []
        errors = []
        key = f"{label}_rmse"
        for scale in SCALES:
            selected = [row for row in rows if row["scale_multiplier"] == scale]
            mean, sd = _mean_sd(selected, key)
            means.append(mean)
            errors.append(sd)
            axes[1, 1].scatter(
                [scale] * len(selected),
                [row[key] for row in selected],
                color=color,
                alpha=0.22,
                s=12,
            )
        axes[1, 1].errorbar(
            SCALES,
            means,
            yerr=errors,
            marker="o",
            linewidth=1.2,
            capsize=2,
            color=color,
            label=label.replace("dot", "̇").replace("_", "/"),
        )
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylabel("Component RMSE")
    axes[1, 1].set_xticks(SCALES)
    axes[1, 1].grid(alpha=0.2)
    axes[1, 1].legend(fontsize=7, ncol=2)

    for axis in axes.flat:
        axis.set_xlabel("Training-data multiplier")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Linear forced oscillator: passive short-trajectory data scaling")
    figure.savefig(ROOT / "summary.png", dpi=220)
    plt.close(figure)

    output = {
        "schema_version": 1,
        "scales": list(SCALES),
        "model_seeds_per_scale": len(SEEDS),
        "summary_by_scale": summaries,
        "wandb_run_ids": [row["wandb_run_id"] for row in rows],
        "artifacts": {
            "figure": str(ROOT / "summary.png"),
            "per_run_table": str(ROOT / "per_run_metrics.csv"),
            "scale_table": str(ROOT / "summary_by_scale.csv"),
        },
    }
    (ROOT / "summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

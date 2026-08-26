"""Collect five-seed hidden-input results and render the required figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CONDITIONS = (
    "oracle",
    "hidden_known_direction",
    "hidden_unknown_direction",
    "autonomous",
)
LABELS = {
    "oracle": "Known u",
    "hidden_known_direction": "Hidden u, known g",
    "hidden_unknown_direction": "Hidden u, unknown g",
    "autonomous": "Autonomous",
}
SEEDS = (42, 43, 44, 45, 46)
TRUE_J = np.asarray([[0.0, 1.0, 0.0], [-1.0, -0.2, 0.3]])


def _scalar_metrics(result: dict) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {
        "condition": result["condition"],
        "model_seed": result["model_seed"],
        "data_seed": result["data_seed"],
        "noise": result["nominal_observation_noise"],
        "best_round": result["best_round"],
        "best_validation_loss": result["best_validation_loss"],
        "wandb_run_id": result["wandb"]["run_id"] or "",
        "wandb_run_url": result["wandb"]["run_url"] or "",
    }
    row.update(
        {
            key: value
            for key, value in result["metrics"].items()
            if isinstance(value, (int, float))
        }
    )
    return row


def _load_runs(noise_dir: Path) -> tuple[list[dict], dict[tuple[str, int], dict]]:
    rows = []
    arrays = {}
    missing = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            run_dir = noise_dir / condition / f"seed_{seed}"
            result_path = run_dir / "results.json"
            arrays_path = run_dir / "evaluation_arrays.npz"
            if not result_path.exists() or not arrays_path.exists():
                missing.append(str(run_dir))
                continue
            result = json.loads(result_path.read_text())
            rows.append(_scalar_metrics(result))
            arrays[(condition, seed)] = dict(np.load(arrays_path))
    if missing:
        raise FileNotFoundError(
            "The result matrix is incomplete; missing:\n" + "\n".join(missing)
        )
    return rows, arrays


def _write_tables(output_dir: Path, rows: list[dict]) -> list[dict]:
    keys = sorted({key for row in rows for key in row})
    with (output_dir / "per_seed_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    metric_keys = [
        key
        for key in keys
        if key not in {"condition", "model_seed", "data_seed", "noise", "wandb_run_id", "wandb_run_url"}
    ]
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        for key in metric_keys:
            values = np.asarray(
                [row.get(key, np.nan) for row in selected], dtype=float
            )
            finite = values[np.isfinite(values)]
            summary.append(
                {
                    "condition": condition,
                    "metric": key,
                    "mean": float(np.mean(finite)) if finite.size else np.nan,
                    "sd": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
                    "n": int(finite.size),
                }
            )
    with (output_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("condition", "metric", "mean", "sd", "n"))
        writer.writeheader()
        writer.writerows(summary)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def _mean_full_jacobian(arrays: dict, condition: str) -> np.ndarray:
    values = []
    for seed in SEEDS:
        jacobian = arrays[(condition, seed)]["predicted_jacobians"]
        mean = np.mean(jacobian, axis=(0, 1))
        if condition == "hidden_unknown_direction":
            mean[:, 2] = arrays[(condition, seed)]["aligned_input_direction"]
        values.append(mean)
    return np.mean(values, axis=0)


def _figure_1(output: Path, arrays: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)
    matrices = (
        ("Analytic", TRUE_J),
        ("Oracle mean", _mean_full_jacobian(arrays, "oracle")),
        ("Full-hidden mean", _mean_full_jacobian(arrays, "hidden_unknown_direction")),
    )
    limit = max(np.max(np.abs(matrix)) for _, matrix in matrices)
    for axis, (title, matrix) in zip(axes, matrices, strict=True):
        image = axis.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_title(title)
        axis.set_xticks(range(3), ("q", "v", "u"))
        axis.set_yticks(range(2), ("q-dot", "v-dot"))
        for row in range(2):
            for column in range(3):
                axis.text(column, row, f"{matrix[row, column]:.3f}", ha="center", va="center")
    figure.colorbar(image, ax=axes, shrink=0.8)
    figure.savefig(output / "figure_1_analytic_vs_learned_jacobian.png", dpi=200)
    plt.close(figure)


def _figure_2(output: Path, arrays: dict) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, constrained_layout=True)
    for row in range(2):
        for column in range(3):
            axis = axes[row, column]
            for seed in SEEDS:
                values = arrays[("hidden_unknown_direction", seed)]["predicted_jacobians"][..., row, column].reshape(-1)
                axis.plot(values[:: max(1, values.size // 1500)], alpha=0.35, linewidth=0.7)
            axis.axhline(TRUE_J[row, column], color="black", linestyle="--")
            axis.set_title(f"J[{row},{column}]")
            axis.set_ylabel("learned value")
    axes[-1, 1].set_xlabel("held-out evaluation point (subsampled)")
    figure.savefig(output / "figure_2_learned_jacobian_components.png", dpi=200)
    plt.close(figure)


def _figure_3(output: Path, arrays: dict) -> None:
    data = arrays[("hidden_unknown_direction", 42)]
    times = data["times"]
    figure, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for trajectory, axis in enumerate(axes):
        axis.plot(times, data["true_inputs"][trajectory], color="black", label="true")
        axis.plot(times, data["aligned_inferred_inputs"][trajectory], label="inferred")
        axis.set_ylabel(f"u, test {trajectory}")
    axes[0].legend()
    axes[-1].set_xlabel("time")
    figure.savefig(output / "figure_3_hidden_input_traces.png", dpi=200)
    plt.close(figure)


def _figure_4(output: Path, arrays: dict, rows: list[dict]) -> None:
    true = np.concatenate([arrays[("hidden_unknown_direction", seed)]["true_inputs"].reshape(-1) for seed in SEEDS])
    inferred = np.concatenate([arrays[("hidden_unknown_direction", seed)]["aligned_inferred_inputs"].reshape(-1) for seed in SEEDS])
    r2 = np.mean([row["input_r2"] for row in rows if row["condition"] == "hidden_unknown_direction"])
    figure, axis = plt.subplots(figsize=(5, 5), constrained_layout=True)
    axis.hexbin(true, inferred, gridsize=80, mincnt=1, cmap="viridis")
    limits = [min(np.min(true), np.min(inferred)), max(np.max(true), np.max(inferred))]
    axis.plot(limits, limits, color="black", linestyle="--")
    axis.set(xlabel="true u", ylabel="globally aligned inferred u", title=f"Full hidden; mean seed R2={r2:.3f}")
    figure.savefig(output / "figure_4_hidden_input_scatter.png", dpi=200)
    plt.close(figure)


def _figure_5(output: Path, arrays: dict) -> None:
    learned = np.stack([arrays[("hidden_unknown_direction", seed)]["aligned_input_direction"] for seed in SEEDS])
    figure, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    x = np.arange(2)
    axis.bar(x - 0.18, [0.0, 0.3], width=0.36, label="true")
    axis.bar(x + 0.18, learned.mean(axis=0), width=0.36, yerr=learned.std(axis=0, ddof=1), label="learned mean ± SD")
    axis.set_xticks(x, ("q direction", "v direction"))
    axis.set_ylabel("input column")
    axis.legend()
    figure.savefig(output / "figure_5_input_direction.png", dpi=200)
    plt.close(figure)


def _figure_6(output: Path, arrays: dict) -> None:
    figure, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True, constrained_layout=True)
    for row, condition in enumerate(CONDITIONS):
        data = arrays[(condition, 42)]
        for coordinate in range(2):
            axis = axes[row, coordinate]
            axis.plot(data["times"], data["true_states"][0, :, coordinate], color="black", label="true")
            axis.plot(data["times"], data["predicted_states"][0, :, coordinate], label="predicted")
            axis.set_ylabel(f"{LABELS[condition]}\n{('q','v')[coordinate]}")
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("time")
    axes[-1, 1].set_xlabel("time")
    figure.savefig(output / "figure_6_trajectory_examples.png", dpi=200)
    plt.close(figure)


def _figure_7(output: Path, rows: list[dict]) -> None:
    metrics = (
        ("ten_step_trajectory_mse", "10-step trajectory MSE", True),
        ("state_jacobian_normalized_frobenius", "State-J normalized error", False),
        ("input_direction_cosine", "Input-direction cosine", False),
        ("input_r2", "Hidden-input R2", False),
    )
    figure, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    for axis, (metric, title, log_scale) in zip(axes, metrics, strict=True):
        means, deviations = [], []
        for condition in CONDITIONS:
            values = np.asarray([row.get(metric, np.nan) for row in rows if row["condition"] == condition], dtype=float)
            values = values[np.isfinite(values)]
            means.append(np.mean(values) if values.size else np.nan)
            deviations.append(np.std(values, ddof=1) if values.size > 1 else np.nan)
        axis.bar(range(4), means, yerr=deviations)
        axis.set_xticks(range(4), [LABELS[value] for value in CONDITIONS], rotation=35, ha="right")
        axis.set_title(title)
        if log_scale:
            axis.set_yscale("log")
    figure.suptitle("Mean ± SD across five fixed model seeds")
    figure.savefig(output / "figure_7_condition_summary.png", dpi=200)
    plt.close(figure)


def _figure_8(output: Path, arrays: dict) -> None:
    data = arrays[("hidden_unknown_direction", 42)]
    times = data["times"]
    split = times.size // 2
    figure, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for trajectory, axis in enumerate(axes):
        axis.axvspan(times[0], times[split - 1], color="tab:blue", alpha=0.08, label="coefficient inference")
        axis.axvspan(times[split], times[-1], color="tab:orange", alpha=0.08, label="held out")
        axis.plot(times, data["true_inputs"][trajectory], color="black")
        axis.plot(times, data["half_aligned_inferred_inputs"][trajectory])
        axis.axvline(times[split], color="black", linestyle=":")
        axis.set_ylabel(f"u, test {trajectory}")
    axes[0].legend()
    axes[-1].set_xlabel("time")
    figure.savefig(output / "figure_8_future_input_inference.png", dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/hidden_input/linear"))
    parser.add_argument("--noise", type=float, required=True)
    args = parser.parse_args()
    noise_dir = args.root / f"noise_{args.noise}"
    output = noise_dir / "summary"
    output.mkdir(parents=True, exist_ok=True)
    rows, arrays = _load_runs(noise_dir)
    _write_tables(output, rows)
    _figure_1(output, arrays)
    _figure_2(output, arrays)
    _figure_3(output, arrays)
    _figure_4(output, arrays, rows)
    _figure_5(output, arrays)
    _figure_6(output, arrays)
    _figure_7(output, rows)
    _figure_8(output, arrays)
    print(output)


if __name__ == "__main__":
    main()

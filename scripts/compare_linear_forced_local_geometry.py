"""Compare matched passive, x/v-branched, and x/v/t-branched models."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-geometry-compare-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-geometry-compare-cache")

import matplotlib.pyplot as plt
import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPOSITORY_ROOT / "outputs/linear_forced_oscillator/geometry"
CONDITIONS = {
    "passive": "linear_forced_geometry_passive",
    "x/v branched": "linear_forced_geometry_xv",
    "x/v/t branched": "linear_forced_geometry_xvt",
}
CONDITION_DIRECTORIES = {
    "passive": "passive",
    "x/v branched": "xv",
    "x/v/t branched": "xvt",
}


def _checkpoint(run_root: Path, results: dict[str, Any]) -> Path:
    run_id = results["wandb"]["run_id"]
    project = results["wandb"]["project"]
    candidates = sorted(
        (run_root / "artifacts" / project / run_id / "checkpoints").glob(
            "epoch=*.ckpt"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one authoritative checkpoint under {run_root}")
    return candidates[0]


def _predict_jacobians(model: torch.nn.Module, values: np.ndarray) -> np.ndarray:
    predictions = []
    parameter = next(model.parameters())
    dtype = parameter.dtype
    device = parameter.device
    with torch.inference_mode():
        for start in range(0, values.shape[0], 2):
            batch = torch.as_tensor(
                values[start : start + 2], dtype=dtype, device=device
            )
            predictions.append(model.get_pred_jacs(batch).cpu().numpy())
    return np.concatenate(predictions)


def _mean_std(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted(records[0])
    return {
        key: {
            "mean": float(np.mean([record[key] for record in records])),
            "std": float(np.std([record[key] for record in records], ddof=1))
            if len(records) > 1
            else 0.0,
        }
        for key in keys
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    payload: dict[str, object] = {
        "schema_version": 1,
        "model_run_numbers": args.seeds,
        "metric_source": "each run's full post-fit clean-heldout evaluation loader",
        "conditions": {},
    }
    condition_predictions: dict[str, np.ndarray] = {}
    heldout_values = None
    plot_states = None
    true_jacobians = None
    omega = None

    for condition_name, experiment in CONDITIONS.items():
        per_seed = []
        predictions = []
        for seed in args.seeds:
            cfg = initialize_config(
                load_config(
                    overrides=[
                        f"+experiment={experiment}",
                        f"training.run_number={seed}",
                    ]
                )
            )
            run_root = (
                OUTPUT_ROOT / CONDITION_DIRECTORIES[condition_name] / f"seed_{seed}"
            )
            results_path = run_root / "results.json"
            results = json.loads(results_path.read_text())
            heldout_cfg = cfg.evaluation.test_conditions.clean_heldout
            equation, solution, dt = make_heldout_test_trajectories(
                cfg,
                save_dir=cfg.data.cache_dir,
                verbose=False,
                heldout_config=heldout_cfg,
            )
            values = np.asarray(solution["values"])
            if heldout_values is None:
                heldout_values = values
                flattened = values.reshape(-1, values.shape[-1])
                plot_indices = np.linspace(
                    0,
                    flattened.shape[0] - 1,
                    num=min(768, flattened.shape[0]),
                    dtype=int,
                )
                plot_states = flattened[plot_indices][np.newaxis, ...]
                true_jacobians = np.asarray(
                    equation.jac(plot_states, np.arange(plot_states.shape[1]))
                )
                omega = float(equation.omega)
            elif not np.array_equal(values, heldout_values):
                raise RuntimeError("Held-out values differ across matched conditions")

            seed_everything(int(cfg.data.flow.random_state + seed))
            model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
            checkpoint_path = _checkpoint(run_root, results)
            checkpoint = torch.load(
                checkpoint_path,
                map_location=args.device,
                weights_only=False,
            )
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.to(args.device).eval()
            predicted = _predict_jacobians(model, plot_states)
            if not np.all(predicted[..., 2, :] == 0.0):
                raise RuntimeError("Structured final Jacobian row is not exactly zero")
            predictions.append(predicted)
            trajectory_metrics = results["conditions"]["clean_heldout"]
            jacobian_metrics = {
                key.removeprefix("jacobian/"): float(value)
                for key, value in trajectory_metrics.items()
                if key.startswith("jacobian/")
            }
            jacobian_metrics.update(
                {
                    "t_x_rmse": 0.0,
                    "t_v_rmse": 0.0,
                    "t_t_rmse": 0.0,
                    "t_x_pred_mean": 0.0,
                    "t_v_pred_mean": 0.0,
                    "t_t_pred_mean": 0.0,
                }
            )
            jacobian_metrics.update(
                {
                    "trajectory_physical_free_run_mse": float(
                        trajectory_metrics["trajectory/physical_free_run_mse"]
                    ),
                    "trajectory_physical_r2": float(
                        trajectory_metrics["trajectory/physical_r2_score"]
                    ),
                }
            )
            per_seed.append(
                {
                    "run_number": seed,
                    "model_initialization_seed": int(cfg.data.flow.random_state + seed),
                    "wandb_run_id": results["wandb"]["run_id"],
                    "checkpoint": str(checkpoint_path.relative_to(REPOSITORY_ROOT)),
                    "metrics": jacobian_metrics,
                }
            )
        condition_predictions[condition_name] = np.stack(predictions)
        payload["conditions"][condition_name] = {
            "per_seed": per_seed,
            "summary": _mean_std([record["metrics"] for record in per_seed]),
        }

    output_json = OUTPUT_ROOT / "comparison.json"
    _write_json(output_json, payload)

    table_metrics = (
        ("trajectory_physical_r2", "Trajectory physical R2"),
        ("physical_block_r2", "Physical block R2"),
        ("time_column_r2", "Time column R2"),
        ("full_r2", "Full Jacobian R2"),
    )
    with (OUTPUT_ROOT / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Training geometry", *[label for _, label in table_metrics]])
        for condition_name in CONDITIONS:
            summary = payload["conditions"][condition_name]["summary"]
            writer.writerow(
                [condition_name, *[summary[key]["mean"] for key, _ in table_metrics]]
            )

    assert plot_states is not None and true_jacobians is not None and omega is not None
    phase = np.mod(omega * plot_states[..., 2].reshape(-1), 2.0 * np.pi)
    true_forcing = true_jacobians[..., 1, 2].reshape(-1)
    bin_edges = np.linspace(0.0, 2.0 * np.pi, 49)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_indices = np.clip(np.digitize(phase, bin_edges) - 1, 0, centers.size - 1)
    true_binned = np.array(
        [np.mean(true_forcing[bin_indices == index]) for index in range(centers.size)]
    )
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.plot(centers, true_binned, color="black", linewidth=2.5, label="analytic")
    colors = ("tab:gray", "tab:blue", "tab:orange")
    for (condition_name, predictions), color in zip(
        condition_predictions.items(), colors, strict=True
    ):
        seed_curves = []
        for prediction in predictions:
            forcing = prediction[..., 1, 2].reshape(-1)
            seed_curves.append(
                [np.mean(forcing[bin_indices == index]) for index in range(centers.size)]
            )
        seed_curves = np.asarray(seed_curves)
        mean = np.mean(seed_curves, axis=0)
        std = np.std(seed_curves, axis=0)
        axis.plot(centers, mean, color=color, linewidth=2, label=condition_name)
        axis.fill_between(centers, mean - std, mean + std, color=color, alpha=0.16)
    axis.set_xlabel(r"forcing phase $\omega t \;\mathrm{mod}\;2\pi$")
    axis.set_ylabel(r"$\partial \dot v / \partial t$")
    axis.set_title("Held-out time-dependent Jacobian component")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.savefig(OUTPUT_ROOT / "time_column_comparison.png", dpi=180)
    plt.close(figure)

    component_labels = (
        (r"$\partial \dot{x}/\partial x$", r"$\partial \dot{x}/\partial v$", r"$\partial \dot{x}/\partial t$"),
        (r"$\partial \dot{v}/\partial x$", r"$\partial \dot{v}/\partial v$", r"$\partial \dot{v}/\partial t$"),
        (r"$\partial \dot{t}/\partial x$", r"$\partial \dot{t}/\partial v$", r"$\partial \dot{t}/\partial t$"),
    )
    figure, axes = plt.subplots(
        3,
        3,
        figsize=(14, 10),
        sharex=True,
        constrained_layout=True,
    )
    legend_handles = None
    legend_labels = None
    for row in range(3):
        for column in range(3):
            axis = axes[row, column]
            true_values = true_jacobians[..., row, column].reshape(-1)
            true_curve = np.array(
                [
                    np.mean(true_values[bin_indices == index])
                    for index in range(centers.size)
                ]
            )
            axis.plot(
                centers,
                true_curve,
                color="black",
                linewidth=2.25,
                label="analytic",
            )
            for (condition_name, predictions), color in zip(
                condition_predictions.items(), colors, strict=True
            ):
                seed_curves = []
                for prediction in predictions:
                    component = prediction[..., row, column].reshape(-1)
                    seed_curves.append(
                        [
                            np.mean(component[bin_indices == index])
                            for index in range(centers.size)
                        ]
                    )
                seed_curves = np.asarray(seed_curves)
                mean = np.mean(seed_curves, axis=0)
                std = np.std(seed_curves, axis=0)
                axis.plot(
                    centers,
                    mean,
                    color=color,
                    linewidth=1.6,
                    label=condition_name,
                )
                axis.fill_between(
                    centers,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.13,
                )
            axis.set_title(component_labels[row][column])
            axis.grid(alpha=0.22)
            if row == 2:
                axis.set_xlabel(r"forcing phase $\omega t \;\mathrm{mod}\;2\pi$")
            if column == 0:
                axis.set_ylabel("Jacobian value")
            if row == 2:
                axis.set_ylim(-0.01, 0.01)
            if legend_handles is None:
                legend_handles, legend_labels = axis.get_legend_handles_labels()
    assert legend_handles is not None and legend_labels is not None
    figure.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=4,
        frameon=False,
    )
    figure.suptitle(
        "All augmented Jacobian components on common clean held-out states",
        y=0.995,
    )
    figure.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.91))
    figure.savefig(
        OUTPUT_ROOT / "all_components_comparison.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

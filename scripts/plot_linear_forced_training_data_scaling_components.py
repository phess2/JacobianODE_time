#!/usr/bin/env python3
"""Plot component-wise Jacobian recovery for selected training-data scales."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.training.model_factory import make_model


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = (
    REPO_ROOT / "outputs" / "linear_forced_oscillator" / "training_data_scaling"
)
SCALES = (1, 3, 10, 20)
MODEL_SEEDS = (0, 1, 2)
BASE_TRAJECTORIES = 312
PHASE_BINS = 48
COMPONENTS = (
    (0, 0, r"$\partial\dot{x}/\partial x$"),
    (0, 1, r"$\partial\dot{x}/\partial v$"),
    (0, 2, r"$\partial\dot{x}/\partial t$"),
    (1, 0, r"$\partial\dot{v}/\partial x$"),
    (1, 1, r"$\partial\dot{v}/\partial v$"),
    (1, 2, r"$\partial\dot{v}/\partial t$"),
)
SCALE_COLORS = {1: "#777777", 3: "#4477AA", 10: "#EE7733", 20: "#228833"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--phase-bins", type=int, default=PHASE_BINS)
    return parser.parse_args()


def checkpoint_for(run_root: Path, results: dict[str, object]) -> Path:
    wandb = results["wandb"]
    if not isinstance(wandb, dict):
        raise TypeError(f"Malformed W&B metadata in {run_root / 'results.json'}")
    run_id = str(wandb["run_id"])
    project = str(wandb["project"])
    checkpoints = sorted(
        (run_root / "artifacts" / project / run_id / "checkpoints").glob(
            "epoch=*.ckpt"
        )
    )
    if len(checkpoints) != 1:
        raise RuntimeError(
            f"Expected one authoritative checkpoint for {run_root}, got {checkpoints}"
        )
    return checkpoints[0]


@torch.inference_mode()
def predict_jacobians(model: torch.nn.Module, values: np.ndarray) -> np.ndarray:
    tensor = torch.as_tensor(values, dtype=torch.float32, device=model.device)
    predicted = model.get_pred_jacs(tensor)
    return predicted.detach().cpu().numpy()


def phase_bin_curves(
    phases: np.ndarray,
    values: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    wrapped = np.mod(np.asarray(phases).reshape(-1), 2.0 * np.pi)
    flat_values = np.asarray(values).reshape(-1, *values.shape[-2:])
    edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_ids = np.clip(np.digitize(wrapped, edges) - 1, 0, n_bins - 1)
    curves = np.full((n_bins, *flat_values.shape[-2:]), np.nan)
    for bin_id in range(n_bins):
        selected = bin_ids == bin_id
        if np.any(selected):
            curves[bin_id] = np.mean(flat_values[selected], axis=0)
    if np.isnan(curves).any():
        raise RuntimeError("At least one forcing-phase bin is empty")
    return centers, curves


def load_scale(
    scale: int,
    device: torch.device,
    n_bins: int,
    reference_states: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]]]:
    seed_curves: list[np.ndarray] = []
    run_records: list[dict[str, str]] = []
    centers: np.ndarray | None = None
    true_curve: np.ndarray | None = None
    heldout_states: np.ndarray | None = None

    for model_seed in MODEL_SEEDS:
        cfg = initialize_config(
            load_config(
                overrides=[
                    "+experiment=linear_forced_training_data_scaling",
                    f"data_scale_multiplier={scale}",
                    (
                        "data.training_sampling.trajectory_params.num_ics="
                        f"{BASE_TRAJECTORIES * scale}"
                    ),
                    f"training.run_number={model_seed}",
                ]
            )
        )
        equation, solution, dt = make_heldout_test_trajectories(
            cfg,
            save_dir=cfg.data.cache_dir,
            verbose=False,
            heldout_config=cfg.evaluation.test_conditions.clean_heldout,
        )
        values = np.asarray(solution["values"])
        flattened = values.reshape(-1, values.shape[-1])
        plot_indices = np.linspace(
            0,
            flattened.shape[0] - 1,
            num=min(768, flattened.shape[0]),
            dtype=int,
        )
        states = flattened[plot_indices]
        if reference_states is not None and not np.array_equal(states, reference_states):
            raise RuntimeError(f"Held-out states differ at {scale}x seed {model_seed}")
        if heldout_states is None:
            heldout_states = states

        phases = float(equation.omega) * states[:, 2]
        exact = np.asarray(
            equation.jac(states[None, ...], np.arange(states.shape[0]))
        )[0]
        this_centers, this_true_curve = phase_bin_curves(phases, exact, n_bins)
        if centers is None:
            centers = this_centers
            true_curve = this_true_curve
        elif not np.array_equal(this_true_curve, true_curve):
            raise RuntimeError("Analytic Jacobian changed across model seeds")

        run_root = OUTPUT_ROOT / f"scale_{scale}x" / f"seed_{model_seed}"
        results = json.loads((run_root / "results.json").read_text())
        checkpoint = checkpoint_for(run_root, results)

        seed_everything(int(cfg.data.flow.random_state) + model_seed)
        model = make_model(cfg, float(dt), eq=equation, mu=0.0, sigma=1.0)
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device)
        model.eval()

        predicted = predict_jacobians(model, states[None, ...])[0]
        if not np.array_equal(predicted[:, 2, :], np.zeros_like(predicted[:, 2, :])):
            raise RuntimeError(f"Fixed augmented row is nonzero at {scale}x seed {model_seed}")
        _, predicted_curve = phase_bin_curves(phases, predicted, n_bins)
        seed_curves.append(predicted_curve)
        run_records.append(
            {
                "scale": f"{scale}x",
                "model_seed": str(model_seed),
                "wandb_run_id": str(results["wandb"]["run_id"]),
                "checkpoint": str(checkpoint.relative_to(REPO_ROOT)),
            }
        )

    assert centers is not None and true_curve is not None and heldout_states is not None
    return centers, true_curve, np.stack(seed_curves), heldout_states, run_records


def component_limits(
    true_curve: np.ndarray,
    scale_curves: dict[int, np.ndarray],
) -> dict[tuple[int, int], tuple[float, float]]:
    limits: dict[tuple[int, int], tuple[float, float]] = {}
    for row, col, _ in COMPONENTS:
        arrays = [true_curve[:, row, col]]
        arrays.extend(curves[:, :, row, col].reshape(-1) for curves in scale_curves.values())
        values = np.concatenate(arrays)
        low = float(np.min(values))
        high = float(np.max(values))
        span = high - low
        padding = max(0.08 * span, 0.04)
        limits[(row, col)] = (low - padding, high + padding)
    return limits


def configure_axes(
    axes: np.ndarray,
    limits: dict[tuple[int, int], tuple[float, float]],
) -> None:
    ticks = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi]
    labels = ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
    for axis, (row, col, label) in zip(axes.flat, COMPONENTS, strict=True):
        axis.set_title(label)
        axis.set_xlim(0.0, 2.0 * np.pi)
        axis.set_ylim(*limits[(row, col)])
        axis.set_xticks(ticks, labels)
        axis.grid(alpha=0.22, linewidth=0.7)
    axes[1, 0].set_xlabel(r"forcing phase $\omega t$")
    axes[1, 1].set_xlabel(r"forcing phase $\omega t$")
    axes[1, 2].set_xlabel(r"forcing phase $\omega t$")
    axes[0, 0].set_ylabel("Jacobian value")
    axes[1, 0].set_ylabel("Jacobian value")


def plot_single_scale(
    scale: int,
    centers: np.ndarray,
    true_curve: np.ndarray,
    seed_curves: np.ndarray,
    limits: dict[tuple[int, int], tuple[float, float]],
) -> Path:
    color = SCALE_COLORS[scale]
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 6.4))
    for axis, (row, col, _) in zip(axes.flat, COMPONENTS, strict=True):
        analytic = true_curve[:, row, col]
        mean = np.mean(seed_curves[:, :, row, col], axis=0)
        std = np.std(seed_curves[:, :, row, col], axis=0, ddof=1)
        axis.plot(centers, analytic, color="black", linewidth=2.2, label="analytic")
        for seed_index, model_seed in enumerate(MODEL_SEEDS):
            axis.plot(
                centers,
                seed_curves[seed_index, :, row, col],
                color=color,
                alpha=0.32,
                linewidth=1.0,
                label=f"seed {model_seed}",
            )
        axis.fill_between(centers, mean - std, mean + std, color=color, alpha=0.18)
        axis.plot(centers, mean, color=color, linewidth=2.2, label="mean ± SD")
    configure_axes(axes, limits)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=5,
        frameon=False,
    )
    figure.suptitle(
        f"Linear forced oscillator: component-wise Jacobian recovery ({scale}× data)",
        fontsize=14,
        y=0.99,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    output = OUTPUT_ROOT / f"components_{scale}x.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_comparison(
    centers: np.ndarray,
    true_curve: np.ndarray,
    scale_curves: dict[int, np.ndarray],
    limits: dict[tuple[int, int], tuple[float, float]],
) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 6.4))
    for axis, (row, col, _) in zip(axes.flat, COMPONENTS, strict=True):
        axis.plot(
            centers,
            true_curve[:, row, col],
            color="black",
            linewidth=2.3,
            label="analytic",
        )
        for scale in SCALES:
            color = SCALE_COLORS[scale]
            values = scale_curves[scale][:, :, row, col]
            mean = np.mean(values, axis=0)
            std = np.std(values, axis=0, ddof=1)
            axis.fill_between(centers, mean - std, mean + std, color=color, alpha=0.14)
            axis.plot(centers, mean, color=color, linewidth=2.0, label=f"{scale}× mean ± SD")
    configure_axes(axes, limits)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=5,
        frameon=False,
    )
    figure.suptitle(
        "Linear forced oscillator: Jacobian components across training-data scales",
        fontsize=14,
        y=0.99,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    scales_label = "_".join(f"{scale}x" for scale in SCALES)
    output = OUTPUT_ROOT / f"components_comparison_{scales_label}.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    scale_curves: dict[int, np.ndarray] = {}
    run_records: list[dict[str, str]] = []
    reference_states: np.ndarray | None = None
    centers: np.ndarray | None = None
    true_curve: np.ndarray | None = None
    for scale in SCALES:
        (
            this_centers,
            this_true_curve,
            scale_curves[scale],
            heldout_states,
            records,
        ) = load_scale(scale, device, args.phase_bins, reference_states)
        if reference_states is None:
            reference_states = heldout_states
            centers = this_centers
            true_curve = this_true_curve
        elif not np.array_equal(this_true_curve, true_curve):
            raise RuntimeError(f"Analytic Jacobian differs at {scale}x")
        run_records.extend(records)

    assert reference_states is not None and centers is not None and true_curve is not None
    limits = component_limits(true_curve, scale_curves)
    outputs = [
        plot_single_scale(scale, centers, true_curve, scale_curves[scale], limits)
        for scale in SCALES
    ]
    outputs.append(plot_comparison(centers, true_curve, scale_curves, limits))

    manifest = {
        "description": "Component-wise analytic and learned Jacobians by forcing phase",
        "scales": list(SCALES),
        "model_seeds": list(MODEL_SEEDS),
        "phase_bins": args.phase_bins,
        "heldout_state_count": int(reference_states.shape[0]),
        "heldout_sha256": hashlib.sha256(reference_states.tobytes()).hexdigest(),
        "outputs": [str(path.relative_to(REPO_ROOT)) for path in outputs],
        "runs": run_records,
    }
    manifest_path = OUTPUT_ROOT / "component_plots.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    for output in outputs:
        print(output)
    print(manifest_path)


if __name__ == "__main__":
    main()

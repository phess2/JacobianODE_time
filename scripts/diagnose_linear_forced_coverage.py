"""Compare phase-conditioned state coverage for long and short-reset training data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import (
    create_dataloaders,
    make_training_sampling_trajectories,
    make_trajectories,
)


def phase_binned_standard_deviation(
    values: np.ndarray,
    *,
    omega: float,
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return bin centers, counts, and within-bin x/v standard deviations."""
    phase = np.mod(omega * values[..., 2], 2.0 * np.pi)
    edges = np.linspace(0.0, 2.0 * np.pi, num_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    counts = np.zeros(num_bins, dtype=int)
    standard_deviations = np.zeros((2, num_bins), dtype=float)
    for index in range(num_bins):
        mask = (phase >= edges[index]) & (phase < edges[index + 1])
        counts[index] = int(np.count_nonzero(mask))
        standard_deviations[:, index] = np.std(values[..., :2][mask], axis=0)
    return centers, counts, standard_deviations[0], standard_deviations[1]


def build_coverage_report(
    baseline: np.ndarray,
    short_resets: np.ndarray,
    *,
    omega: float,
    num_bins: int,
) -> dict[str, object]:
    """Build a JSON-serializable phase-conditioned coverage comparison."""
    reports: dict[str, dict[str, object]] = {}
    for name, values in (("baseline", baseline), ("short_resets", short_resets)):
        centers, counts, x_std, v_std = phase_binned_standard_deviation(
            values,
            omega=omega,
            num_bins=num_bins,
        )
        initial_phase = np.mod(omega * values[:, 0, 2], 2.0 * np.pi)
        initial_counts, _ = np.histogram(
            initial_phase,
            bins=np.linspace(0.0, 2.0 * np.pi, num_bins + 1),
        )
        reports[name] = {
            "shape": list(values.shape),
            "total_time_points": int(np.prod(values.shape[:2])),
            "phase_bin_centers": centers.tolist(),
            "phase_bin_counts": counts.tolist(),
            "x_within_phase_std": x_std.tolist(),
            "v_within_phase_std": v_std.tolist(),
            "median_x_within_phase_std": float(np.median(x_std)),
            "median_v_within_phase_std": float(np.median(v_std)),
            "minimum_x_within_phase_std": float(np.min(x_std)),
            "minimum_v_within_phase_std": float(np.min(v_std)),
            "initial_phase_bin_counts": initial_counts.tolist(),
            "initial_x_v_correlation": float(
                np.corrcoef(values[:, 0, 0], values[:, 0, 1])[0, 1]
            ),
            "augmented_time_range": [
                float(np.min(values[..., 2])),
                float(np.max(values[..., 2])),
            ],
        }
    baseline_report = reports["baseline"]
    reset_report = reports["short_resets"]
    return {
        "num_phase_bins": num_bins,
        "phase_bin_width_radians": float(2.0 * np.pi / num_bins),
        "conditions": reports,
        "short_reset_to_baseline_ratio": {
            "total_time_points": float(
                reset_report["total_time_points"]
                / baseline_report["total_time_points"]
            ),
            "median_x_within_phase_std": float(
                reset_report["median_x_within_phase_std"]
                / baseline_report["median_x_within_phase_std"]
            ),
            "median_v_within_phase_std": float(
                reset_report["median_v_within_phase_std"]
                / baseline_report["median_v_within_phase_std"]
            ),
        },
    }


def save_coverage_plot(report: dict[str, object], output_path: Path) -> None:
    """Plot within-phase x and v variation for the two sampling conditions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    conditions = report["conditions"]
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for name, color in (("baseline", "tab:blue"), ("short_resets", "tab:orange")):
        condition = conditions[name]
        phase = np.asarray(condition["phase_bin_centers"])
        axes[0].plot(
            phase,
            condition["x_within_phase_std"],
            marker="o",
            color=color,
            label=name.replace("_", " "),
        )
        axes[1].plot(
            phase,
            condition["v_within_phase_std"],
            marker="o",
            color=color,
            label=name.replace("_", " "),
        )
    axes[0].set_ylabel("within-bin std(x)")
    axes[1].set_ylabel("within-bin std(v)")
    axes[1].set_xlabel(r"forcing phase $\omega t \;\mathrm{mod}\;2\pi$")
    axes[0].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle("Training-state variation within 15-degree forcing-phase bins")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/linear_forced_oscillator/short_resets/coverage"),
    )
    parser.add_argument("--num-bins", type=int, default=24)
    args = parser.parse_args()

    cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_short_resets"])
    )
    seed_everything(int(cfg.data.flow.random_state))
    equation, baseline_solution, _ = make_trajectories(
        cfg,
        save_dir=cfg.data.cache_dir,
    )
    _, _, _, baseline_split = create_dataloaders(
        cfg,
        baseline_solution["values"],
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    _, reset_solution, _ = make_training_sampling_trajectories(
        cfg,
        save_dir=cfg.data.cache_dir,
    )
    baseline_training = baseline_split["train_trajs"].sequence.numpy()
    short_resets = reset_solution["values"]
    report = build_coverage_report(
        baseline_training,
        short_resets,
        omega=float(equation.omega),
        num_bins=args.num_bins,
    )

    if report["short_reset_to_baseline_ratio"]["total_time_points"] != 1.0:
        raise RuntimeError("Training time-point count does not match the baseline")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "coverage.json"
    plot_path = args.output_dir / "coverage.png"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    save_coverage_plot(report, plot_path)
    print(json.dumps(report["short_reset_to_baseline_ratio"], indent=2))
    print(f"Coverage report: {report_path}")
    print(f"Coverage plot: {plot_path}")


if __name__ == "__main__":
    main()

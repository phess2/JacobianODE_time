"""Measure local augmented-state coverage in the matched oscillator datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-geometry-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-geometry-cache")

import matplotlib.pyplot as plt
import numpy as np

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_training_sampling_trajectories


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPOSITORY_ROOT / "outputs/linear_forced_oscillator/geometry"
CONDITIONS = {
    "passive": ("linear_forced_geometry_passive", 1),
    "x/v branched": ("linear_forced_geometry_xv", 5),
    "x/v/t branched": ("linear_forced_geometry_xvt", 7),
}
ANCHOR_COUNT = 60
LOCAL_RADIUS = 0.10
MAX_NEIGHBORS = 128


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _local_singular_values(
    families: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    spectra = []
    neighbor_counts = []
    for family in families:
        anchor = family[0, 0]
        displacements = (family.reshape(-1, 3) - anchor) / scales
        distances = np.linalg.norm(displacements, axis=1)
        indices = np.flatnonzero((distances > 1.0e-12) & (distances <= LOCAL_RADIUS))
        indices = indices[np.argsort(distances[indices])[:MAX_NEIGHBORS]]
        matrix = displacements[indices]
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        singular_values = np.pad(singular_values, (0, 3 - singular_values.size))
        spectra.append(singular_values / np.sqrt(max(matrix.shape[0], 1)))
        neighbor_counts.append(matrix.shape[0])
    return np.asarray(spectra), np.asarray(neighbor_counts)


def _controlled_start_singular_values(
    families: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    spectra = []
    for family in families:
        displacements = (family[1:, 0] - family[0, 0]) / scales
        singular_values = np.linalg.svd(displacements, compute_uv=False)
        spectra.append(np.pad(singular_values, (0, 3 - singular_values.size)))
    return np.asarray(spectra)


def main() -> None:
    generated: dict[str, tuple[object, np.ndarray, int]] = {}
    for name, (experiment, variants) in CONDITIONS.items():
        cfg = initialize_config(load_config(overrides=[f"+experiment={experiment}"]))
        seed_everything(int(cfg.data.flow.random_state))
        equation, solution, _ = make_training_sampling_trajectories(
            cfg,
            save_dir=cfg.data.cache_dir,
            verbose=False,
        )
        values = np.asarray(solution["values"])
        generated[name] = (cfg, values, variants)

    passive_values = generated["passive"][1]
    scales = np.std(passive_values.reshape(-1, 3), axis=0)
    if np.any(scales <= 0.0):
        raise RuntimeError("All augmented coordinates require a positive normalization scale")

    payload: dict[str, object] = {
        "schema_version": 1,
        "normalization": {
            "source": "empirical standard deviation of all passive training states",
            "scales_x_v_t": scales.tolist(),
        },
        "local_neighborhood": {
            "normalized_radius": LOCAL_RADIUS,
            "maximum_nearest_states_per_anchor": MAX_NEIGHBORS,
            "singular_values_divided_by_sqrt_neighbor_count": True,
        },
        "conditions": {},
    }
    local_medians = {}
    direct_medians = {}
    for name, (cfg, values, variants) in generated.items():
        if variants == 1:
            families = values[:ANCHOR_COUNT, np.newaxis, :, :]
        else:
            families = values.reshape(ANCHOR_COUNT, variants, values.shape[1], 3)
        local_spectra, neighbor_counts = _local_singular_values(families, scales)
        direct_spectra = _controlled_start_singular_values(families, scales)
        local_median = np.median(local_spectra, axis=0)
        direct_median = np.median(direct_spectra, axis=0)
        local_medians[name] = local_median
        direct_medians[name] = direct_median
        smallest_to_largest = np.divide(
            local_spectra[:, -1],
            local_spectra[:, 0],
            out=np.zeros(local_spectra.shape[0]),
            where=local_spectra[:, 0] > 0.0,
        )
        condition_cfg = cfg.data.training_sampling
        payload["conditions"][name] = {
            "trajectory_count": int(values.shape[0]),
            "points_per_trajectory": int(values.shape[1]),
            "available_state_transitions": int(values.shape[0] * (values.shape[1] - 1)),
            "matched_training_windows": int(condition_cfg.max_train_samples),
            "matched_within_window_transitions": int(
                condition_cfg.max_train_samples
                * (int(cfg.data.train_test_params.seq_length) - 1)
            ),
            "median_local_singular_values": local_median.tolist(),
            "median_controlled_start_singular_values": direct_median.tolist(),
            "median_smallest_to_largest_local_ratio": float(
                np.median(smallest_to_largest)
            ),
            "median_local_neighbor_count": float(np.median(neighbor_counts)),
            "minimum_local_neighbor_count": int(np.min(neighbor_counts)),
        }

    xv_cfg = generated["x/v branched"][0]
    xvt_cfg = generated["x/v/t branched"][0]
    perturbations = xvt_cfg.data.training_sampling.trajectory_params.branching_perturbations
    anchor_values = generated["x/v/t branched"][1].reshape(ANCHOR_COUNT, 7, 100, 3)[:, 0, 0]
    forcing_period = 2.0 * np.pi / float(xvt_cfg.data.flow.omega)
    payload["perturbations"] = {
        "epsilon_x": float(perturbations.x),
        "epsilon_v": float(perturbations.v),
        "epsilon_t": float(perturbations.t),
        "epsilon_x_over_anchor_std": float(perturbations.x / np.std(anchor_values[:, 0])),
        "epsilon_v_over_anchor_std": float(perturbations.v / np.std(anchor_values[:, 1])),
        "epsilon_t_over_forcing_period": float(perturbations.t / forcing_period),
        "forcing_phase_displacement_radians": float(
            xvt_cfg.data.flow.omega * perturbations.t
        ),
        "central_difference_sinc_factor": float(
            np.sinc(float(xvt_cfg.data.flow.omega * perturbations.t) / np.pi)
        ),
    }
    payload["anchor_contract"] = {
        "xv_and_xvt_anchor_count": ANCHOR_COUNT,
        "xv_and_xvt_anchors_exactly_equal": bool(
            np.array_equal(
                generated["x/v branched"][1].reshape(ANCHOR_COUNT, 5, 100, 3)[:, 0, 0],
                anchor_values,
            )
        ),
        "physical_perturbations_exactly_equal": bool(
            xv_cfg.data.training_sampling.trajectory_params.branching_perturbations.x
            == perturbations.x
            and xv_cfg.data.training_sampling.trajectory_params.branching_perturbations.v
            == perturbations.v
        ),
    }

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    x = np.arange(1, 4)
    colors = ("tab:gray", "tab:blue", "tab:orange")
    for (name, _), color in zip(CONDITIONS.items(), colors, strict=True):
        axes[0].plot(x, local_medians[name], marker="o", label=name, color=color)
        axes[1].plot(x, direct_medians[name], marker="o", label=name, color=color)
    for axis in axes:
        axis.set_yscale("symlog", linthresh=1.0e-8)
        axis.set_xticks(x, [r"$s_1$", r"$s_2$", r"$s_3$"])
        axis.set_xlabel("singular value (descending)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("median normalized singular value")
    axes[0].set_title("Available local training states")
    axes[1].set_title("Controlled branch starts only")
    axes[1].legend(loc="best")
    plot_path = OUTPUT_ROOT / "geometry_diagnostic.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)
    payload["plot"] = str(plot_path.relative_to(REPOSITORY_ROOT))
    output_path = OUTPUT_ROOT / "geometry_diagnostic.json"
    _write_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

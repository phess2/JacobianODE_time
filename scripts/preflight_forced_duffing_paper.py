"""Generate and verify the paper-matched forced-Duffing data manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import (
    create_dataloaders,
    make_heldout_test_trajectories,
    make_trajectories,
    postprocess_data,
)


def _digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nonautonomous_duffing_paper_match/preflight"),
    )
    args = parser.parse_args()

    tuning = initialize_config(
        load_config(overrides=["+experiment=forced_duffing_paper_tuning"])
    )
    final = initialize_config(
        load_config(overrides=["+experiment=forced_duffing_paper_final"])
    )
    if OmegaConf.to_container(tuning.data, resolve=True) != OmegaConf.to_container(
        final.data, resolve=True
    ):
        raise RuntimeError("Tuning and final data configurations differ")

    data_cfg = tuning.data
    params = data_cfg.trajectory_params
    if int(params.num_ics) != 32:
        raise RuntimeError("Development trajectory count must be 32")
    if params.initial_state_distribution != "normal":
        raise RuntimeError("Physical initial conditions must be normal")
    if list(params.initial_state_mean) != [0.0, 0.0]:
        raise RuntimeError("Physical initial-condition means must be zero")
    if list(params.initial_state_sd) != [0.2, 0.2]:
        raise RuntimeError("Physical initial-condition SDs must be 0.2")
    if float(params.initial_time) != 0.0 or "initial_phase_range" in params:
        raise RuntimeError("All initial clock times must be fixed at zero")
    if list(data_cfg.postprocessing.noise_scale_indices) != [0, 1]:
        raise RuntimeError("Noise scaling must use x and v only")
    if list(data_cfg.postprocessing.noise_apply_indices) != [0, 1]:
        raise RuntimeError("Observation noise must be applied to x and v only")
    if bool(data_cfg.postprocessing.normalize) or bool(params.standardize):
        raise RuntimeError("State standardization and normalization must be disabled")
    if list(data_cfg.augmentation.state_order) != ["x", "v", "t"]:
        raise RuntimeError("Augmented state order must be (x, v, t)")
    if final.model.params.output_dim != 9:
        raise RuntimeError("The model must learn an unconstrained 3x3 Jacobian")

    output_root = "outputs/nonautonomous_duffing_paper_match"
    for cfg in (tuning, final):
        resolved = OmegaConf.to_yaml(cfg, resolve=True)
        if output_root not in resolved:
            raise RuntimeError("New output root missing from composed configuration")
        if "outputs/nonautonomous_duffing/final" in resolved:
            raise RuntimeError("Old final output root appears in new configuration")

    seed_everything(int(data_cfg.flow.random_state))
    _, development, dt = make_trajectories(tuning, save_dir=tuning.data.cache_dir)
    raw = development["values"]
    expected_ics = np.random.default_rng(42).normal(0.0, 0.2, size=(32, 2))
    np.testing.assert_allclose(raw[:, 0, :2], expected_ics)
    np.testing.assert_allclose(raw[:, 0, 2], 0.0)
    if raw.shape != (32, 1200, 3):
        raise RuntimeError(f"Unexpected development shape: {raw.shape}")

    seed_everything(int(data_cfg.flow.random_state))
    noisy = postprocess_data(tuning, raw)
    np.testing.assert_array_equal(noisy[..., 2], raw[..., 2])
    expected_scale_factor = float(
        np.linalg.norm(raw[..., :2], axis=-1).mean() / np.sqrt(2.0)
    )
    if not np.isclose(
        float(tuning.data.postprocessing.scaled_obs_noise),
        float(tuning.data.postprocessing.obs_noise) * expected_scale_factor,
    ):
        raise RuntimeError("Physical-state noise scale does not match the recipe")

    seed_everything(int(data_cfg.flow.random_state))
    _, _, _, trajectories = create_dataloaders(
        tuning,
        noisy,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    split_counts = {
        "train": int(trajectories["train_trajs"].sequence.shape[0]),
        "validation": int(trajectories["val_trajs"].sequence.shape[0]),
        "development_test": int(trajectories["test_trajs"].sequence.shape[0]),
    }
    if split_counts != {"train": 26, "validation": 6, "development_test": 0}:
        raise RuntimeError(f"Unexpected development split: {split_counts}")

    _, heldout, heldout_dt = make_heldout_test_trajectories(
        final,
        save_dir=final.data.cache_dir,
        heldout_config=final.evaluation.test_conditions.clean_heldout,
    )
    clean = heldout["values"]
    if clean.shape != (8, 1200, 3):
        raise RuntimeError(f"Unexpected held-out shape: {clean.shape}")
    np.testing.assert_allclose(clean[:, 0, 2], 0.0)
    if not np.isclose(float(dt), float(heldout_dt)):
        raise RuntimeError("Development and held-out dt differ")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tuning_config.yaml").write_text(
        OmegaConf.to_yaml(tuning, resolve=True), encoding="utf-8"
    )
    (args.output_dir / "final_config.yaml").write_text(
        OmegaConf.to_yaml(final, resolve=True), encoding="utf-8"
    )
    manifest = {
        "schema_version": 1,
        "experiment_configs": {
            "tuning": "forced_duffing_paper_tuning",
            "final": "forced_duffing_paper_final",
            "data": "forced_duffing_paper",
        },
        "wandb_project": tuning.wandb_project,
        "output_root": output_root,
        "old_outputs_overwritten": False,
        "development": {
            "seed": 42,
            "shape": list(raw.shape),
            "split_counts": split_counts,
            "sha256": _digest(raw),
        },
        "heldout": {
            "seed": 43,
            "clean": True,
            "shape": list(clean.shape),
            "trajectory_count": 8,
            "sha256": _digest(clean),
        },
        "initial_conditions": {
            "distribution": "normal",
            "physical_mean": [0.0, 0.0],
            "physical_sd": [0.2, 0.2],
            "initial_time": 0.0,
            "random_initial_phase": False,
        },
        "trajectory": {
            "forcing_periods": 12,
            "samples": 1200,
            "dt": float(dt),
        },
        "observation_noise": {
            "nominal_levels": [0.01, 0.05, 0.1],
            "scale_indices": [0, 1],
            "apply_indices": [0, 1],
            "time_noiseless": True,
            "scale_factor_seed_42_development": expected_scale_factor,
            "normalization": False,
            "standardization": False,
        },
        "augmentation": {
            "state_order": ["x", "v", "t"],
            "time_derivative": 1.0,
            "time_representation": "unwrapped",
            "learned_jacobian_shape": [3, 3],
            "final_row_constrained": False,
        },
        "tuning_final_data_configs_identical": True,
        "special_phase_heldout_test": False,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"manifest": str(manifest_path), **manifest}, indent=2))


if __name__ == "__main__":
    main()

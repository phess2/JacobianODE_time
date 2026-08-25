"""Preflight the 5% physical-state-only training perturbation pathway."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-forced-noise-preflight-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-forced-noise-preflight-cache")

import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import (
    create_heldout_test_dataloader,
    create_training_sampling_dataloaders,
    make_heldout_test_trajectories,
    make_training_sampling_trajectories,
    make_trajectories,
    postprocess_data,
)
from JacobianODE.jacobians.lightning_base import _prepare_trajectory_inputs
from JacobianODE.jacobians.training import make_model


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run_diagnostic(output_path: Path) -> dict[str, object]:
    """Run a deterministic data- and loss-path audit without fitting a model."""
    cfg = initialize_config(
        load_config(
            overrides=["+experiment=linear_forced_short_resets_training_noise"]
        )
    )
    seed = int(cfg.data.flow.random_state)
    seed_everything(seed)
    equation, reference_solution, dt = make_trajectories(
        cfg, save_dir=cfg.data.cache_dir, verbose=False
    )
    _, training_solution, training_dt = make_training_sampling_trajectories(
        cfg, save_dir=cfg.data.cache_dir, verbose=False
    )
    if not np.isclose(float(dt), float(training_dt)):
        raise RuntimeError("Reference and short-reset dt values differ")

    reference_raw = np.asarray(reference_solution["values"])
    training_raw = np.asarray(training_solution["values"])
    reference_values = postprocess_data(
        cfg,
        reference_raw,
        scale_training_perturbation=False,
    )
    training_values = postprocess_data(
        cfg,
        training_raw,
        scale_training_perturbation=True,
    )
    expected_scale = float(cfg.training.lightning.training_perturbation_fraction) * float(
        np.linalg.norm(training_raw[..., :2], axis=-1).mean() / np.sqrt(2.0)
    )
    effective_scale = float(cfg.training.lightning.obs_noise_scale)
    if not np.isclose(effective_scale, expected_scale, rtol=0.0, atol=1e-12):
        raise RuntimeError("Training perturbation was not scaled from physical state")

    seed_everything(seed)
    train_loader, val_loader, _, _ = create_training_sampling_dataloaders(
        cfg,
        training_values,
        reference_values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    train_batch = next(iter(train_loader))
    validation_batch = next(iter(val_loader))
    clean_train_batch = train_batch.clone()
    torch.manual_seed(seed)
    perturbed, label = _prepare_trajectory_inputs(
        train_batch,
        effective_scale,
        noise_indices=list(range(int(equation.physical_state_dim))),
        time_index=int(equation.time_index),
    )
    difference = perturbed - train_batch

    condition_cfg = cfg.evaluation.test_conditions.clean_heldout
    _, heldout_solution, heldout_dt = make_heldout_test_trajectories(
        cfg,
        save_dir=cfg.data.cache_dir,
        verbose=False,
        heldout_config=condition_cfg,
    )
    if not np.isclose(float(dt), float(heldout_dt)):
        raise RuntimeError("Held-out and training dt values differ")
    heldout_values = np.asarray(heldout_solution["values"])
    heldout_loader, _ = create_heldout_test_dataloader(
        cfg,
        heldout_values,
        heldout_config=condition_cfg,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    heldout_batch = next(iter(heldout_loader))
    validation_input, validation_label = _prepare_trajectory_inputs(
        validation_batch,
        0.0,
        noise_indices=[0, 1],
        time_index=2,
    )
    heldout_input, heldout_label = _prepare_trajectory_inputs(
        heldout_batch,
        0.0,
        noise_indices=[0, 1],
        time_index=2,
    )

    model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
    captured_loop_batch: dict[str, torch.Tensor] = {}

    def fake_loop_closure(batch: torch.Tensor, *_args, **_kwargs) -> torch.Tensor:
        captured_loop_batch["value"] = batch.detach().clone()
        return torch.zeros(batch.shape[0], batch.shape[-1], dtype=batch.dtype)

    with patch(
        "JacobianODE.jacobians.lightning_base.loop_closure",
        side_effect=fake_loop_closure,
    ):
        model.loop_closure_model_step(train_batch)

    checks = {
        "x_perturbed": bool(torch.any(difference[..., 0] != 0)),
        "v_perturbed": bool(torch.any(difference[..., 1] != 0)),
        "time_bitwise_unchanged": bool(torch.equal(perturbed[..., 2], train_batch[..., 2])),
        "dt_unchanged": bool(float(dt) == float(training_dt) == float(heldout_dt)),
        "trajectory_labels_clean": bool(torch.equal(label, clean_train_batch)),
        "training_dataset_not_permanently_modified": bool(
            torch.equal(train_batch, clean_train_batch)
        ),
        "reference_dataset_clean": bool(np.array_equal(reference_values, reference_raw)),
        "validation_path_clean": bool(
            torch.equal(validation_input, validation_batch)
            and torch.equal(validation_label, validation_batch)
        ),
        "heldout_path_clean": bool(
            torch.equal(heldout_input, heldout_batch)
            and torch.equal(heldout_label, heldout_batch)
        ),
        "loop_closure_receives_clean_batch": bool(
            torch.equal(captured_loop_batch["value"], clean_train_batch)
        ),
        "loop_closure_does_not_receive_trajectory_perturbation": bool(
            not torch.equal(captured_loop_batch["value"], perturbed)
        ),
        "scale_uses_physical_signal_only": bool(
            np.isclose(effective_scale, expected_scale, rtol=0.0, atol=1e-12)
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Training perturbation preflight failed: {failed}")

    physical_difference = difference[..., :2].detach().cpu().numpy().reshape(-1, 2)
    payload: dict[str, object] = {
        "schema_version": 1,
        "experiment_config": "linear_forced_short_resets_training_noise",
        "nominal_fraction": float(cfg.training.lightning.training_perturbation_fraction),
        "effective_absolute_scale": effective_scale,
        "expected_physical_signal_scale": expected_scale,
        "apply_indices": [0, 1],
        "time_index": 2,
        "dt": float(dt),
        "empirical_noise_mean": physical_difference.mean(axis=0).tolist(),
        "empirical_noise_std": physical_difference.std(axis=0).tolist(),
        "empirical_x_v_noise_correlation": float(
            np.corrcoef(physical_difference[:, 0], physical_difference[:, 1])[0, 1]
        ),
        "checks": checks,
    }
    _write_json(output_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/linear_forced_oscillator/short_resets_training_noise_0.05/"
            "diagnostics/training_perturbation_preflight.json"
        ),
    )
    args = parser.parse_args()
    print(json.dumps(run_diagnostic(args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

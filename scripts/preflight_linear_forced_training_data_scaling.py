"""Validate nested data and the effective budget for the passive scaling sweep."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from JacobianODE.jacobians.core import initialize_config, load_config
from JacobianODE.jacobians.data import (
    create_dataloaders,
    make_heldout_test_trajectories,
    make_trajectories,
    make_training_sampling_trajectories,
)
from JacobianODE.jacobians.data.splitting import get_start_indices


SCALES = (1, 2, 3, 5, 10, 20)
BASE_TRAJECTORIES = 312
OUTPUT = Path(
    "outputs/linear_forced_oscillator/training_data_scaling/preflight.json"
)


def _digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def main() -> None:
    datasets: dict[int, np.ndarray] = {}
    conditions = []
    reference_validation_digest = None
    heldout_digest = None

    for scale in SCALES:
        cfg = initialize_config(
            load_config(
                overrides=[
                    "+experiment=linear_forced_training_data_scaling",
                    f"data_scale_multiplier={scale}",
                    (
                        "data.training_sampling.trajectory_params.num_ics="
                        f"{BASE_TRAJECTORIES * scale}"
                    ),
                ]
            )
        )
        _, training, training_dt = make_training_sampling_trajectories(
            cfg, save_dir=cfg.data.cache_dir
        )
        values = training["values"]
        datasets[scale] = values

        _, reference, reference_dt = make_trajectories(
            cfg, save_dir=cfg.data.cache_dir
        )
        _, validation_loader, _, _ = create_dataloaders(
            cfg,
            reference["values"],
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
        )
        validation_values = validation_loader.dataset.sequence.numpy()
        current_validation_digest = _digest(validation_values)
        if reference_validation_digest is None:
            reference_validation_digest = current_validation_digest
        elif current_validation_digest != reference_validation_digest:
            raise RuntimeError("Validation data changed across scale conditions")

        _, heldout, heldout_dt = make_heldout_test_trajectories(
            cfg,
            save_dir=cfg.data.cache_dir,
            heldout_config=cfg.evaluation.test_conditions.clean_heldout,
        )
        current_heldout_digest = _digest(heldout["values"])
        if heldout_digest is None:
            heldout_digest = current_heldout_digest
        elif current_heldout_digest != heldout_digest:
            raise RuntimeError("Held-out data changed across scale conditions")

        if not np.isclose(training_dt, reference_dt) or not np.isclose(
            training_dt, heldout_dt
        ):
            raise RuntimeError("Training, validation, and held-out dt differ")

        points_per_trajectory = int(values.shape[1])
        starts = get_start_indices(
            int(cfg.data.train_test_params.seq_length),
            int(cfg.data.train_test_params.seq_spacing),
            points_per_trajectory,
        )
        windows = int(values.shape[0] * len(starts))
        batches = int(math.ceil(windows / int(cfg.training.batch_size)))
        limit = float(cfg.training.trainer_params.limit_train_batches)
        batches_per_epoch = int(batches * limit)
        conditions.append(
            {
                "scale_multiplier": scale,
                "training_trajectories": int(values.shape[0]),
                "points_per_trajectory": points_per_trajectory,
                "raw_training_points": int(values.shape[0] * values.shape[1]),
                "training_windows": windows,
                "available_batches": batches,
                "batches_per_epoch": batches_per_epoch,
                "examples_per_epoch": batches_per_epoch
                * int(cfg.training.batch_size),
                "optimizer_steps_per_epoch": int(
                    math.ceil(
                        batches_per_epoch
                        / int(cfg.training.trainer_params.accumulate_grad_batches)
                    )
                ),
                "fraction_of_windows_per_epoch": batches_per_epoch / batches,
                "training_sha256": _digest(values),
            }
        )

    largest = datasets[max(SCALES)]
    for scale, values in datasets.items():
        if not np.array_equal(values, largest[: values.shape[0]]):
            raise RuntimeError(
                f"Scale {scale}x is not an exact prefix of {max(SCALES)}x"
            )

    payload = {
        "status": "passed",
        "observation_noise": 0.0,
        "process_noise": 0.0,
        "base_training_trajectories": BASE_TRAJECTORIES,
        "hierarchy": "1x subset 2x subset 3x subset 5x subset 10x subset 20x",
        "limit_train_batches": 0.342,
        "validation_sha256": reference_validation_digest,
        "clean_heldout_sha256": heldout_digest,
        "conditions": conditions,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

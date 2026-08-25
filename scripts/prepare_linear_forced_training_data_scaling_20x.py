#!/usr/bin/env python3
"""Materialize an exact 10x-prefix extension for the 20x scaling condition."""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from JacobianODE.jacobians.core import initialize_config, load_config
from JacobianODE.jacobians.data import make_training_sampling_trajectories
from JacobianODE.jacobians.data.trajectory import (
    _atomic_pickle_dump,
    _trajectory_cache_path,
)


BASE_TRAJECTORIES = 312
PREFIX_SCALE = 10
TARGET_SCALE = 20
MAX_ALLOWED_SOLVER_DRIFT = 1.0e-8
OUTPUT = Path(
    "outputs/linear_forced_oscillator/training_data_scaling/20x_data_extension.json"
)


def _config(scale: int):
    return initialize_config(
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


def _training_cache_path(cfg) -> Path:
    training_cfg = copy.deepcopy(cfg)
    training_cfg.data.trajectory_params = OmegaConf.merge(
        OmegaConf.create(
            OmegaConf.to_container(training_cfg.data.trajectory_params, resolve=True)
        ),
        OmegaConf.create(
            OmegaConf.to_container(
                training_cfg.data.training_sampling.trajectory_params,
                resolve=True,
            )
        ),
    )
    data_dir = Path(cfg.data.cache_dir) / "dysts_data"
    return Path(_trajectory_cache_path(training_cfg, str(data_dir)))


def _digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def main() -> None:
    prefix_cfg = _config(PREFIX_SCALE)
    target_cfg = _config(TARGET_SCALE)
    _, prefix, prefix_dt = make_training_sampling_trajectories(
        prefix_cfg, save_dir=prefix_cfg.data.cache_dir
    )
    _, target, target_dt = make_training_sampling_trajectories(
        target_cfg, save_dir=target_cfg.data.cache_dir
    )
    prefix_values = np.asarray(prefix["values"])
    target_values = np.asarray(target["values"])
    prefix_count = BASE_TRAJECTORIES * PREFIX_SCALE
    target_count = BASE_TRAJECTORIES * TARGET_SCALE
    if prefix_values.shape[0] != prefix_count or target_values.shape[0] != target_count:
        raise RuntimeError(
            f"Unexpected trajectory counts: {prefix_values.shape[0]}, "
            f"{target_values.shape[0]}"
        )
    if not np.isclose(prefix_dt, target_dt):
        raise RuntimeError("10x and 20x integration time steps differ")
    if not np.array_equal(prefix_values[:, 0], target_values[:prefix_count, 0]):
        raise RuntimeError("20x initial conditions are not an exact extension of 10x")
    max_solver_drift = float(
        np.max(np.abs(prefix_values - target_values[:prefix_count]))
    )
    if max_solver_drift > MAX_ALLOWED_SOLVER_DRIFT:
        raise RuntimeError(
            "20x prefix differs by more than expected solver roundoff: "
            f"{max_solver_drift:.3e}"
        )

    target_path = _training_cache_path(target_cfg)
    with target_path.open("rb") as file:
        payload = pickle.load(file)
    cached_values = np.asarray(payload["sol"]["values"])
    if not np.array_equal(cached_values, target_values):
        raise RuntimeError("Resolved 20x cache does not match the loaded trajectory array")
    original_target_sha256 = _digest(cached_values)
    stitched_values = cached_values.copy()
    stitched_values[:prefix_count] = prefix_values
    payload["sol"]["values"] = stitched_values
    _atomic_pickle_dump(payload, str(target_path))

    with target_path.open("rb") as file:
        materialized = pickle.load(file)["sol"]["values"]
    if not np.array_equal(materialized[:prefix_count], prefix_values):
        raise RuntimeError("Materialized 20x cache does not contain the exact 10x prefix")
    if not np.array_equal(materialized[prefix_count:], target_values[prefix_count:]):
        raise RuntimeError("The independently generated 20x continuation was altered")

    report = {
        "status": "passed",
        "prefix_scale": PREFIX_SCALE,
        "target_scale": TARGET_SCALE,
        "prefix_trajectories": prefix_count,
        "additional_trajectories": target_count - prefix_count,
        "target_trajectories": target_count,
        "maximum_pre_materialization_solver_drift": max_solver_drift,
        "maximum_allowed_solver_drift": MAX_ALLOWED_SOLVER_DRIFT,
        "initial_conditions_exactly_nested": True,
        "prefix_sha256": _digest(prefix_values),
        "original_target_sha256": original_target_sha256,
        "materialized_target_sha256": _digest(materialized),
        "target_cache": str(target_path),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

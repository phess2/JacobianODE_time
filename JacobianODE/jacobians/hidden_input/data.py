"""Leakage-safe data generation for trial-varying Fourier forcing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc

DEFAULT_FREQUENCIES = np.asarray([0.45, 0.73, 1.11, 1.67], dtype=np.float64)


@dataclass(frozen=True)
class ObservedTrajectories:
    """Physical observations exposed to hidden-input training."""

    times: np.ndarray
    states: Mapping[str, np.ndarray]
    nominal_noise: float
    scaled_noise: float


@dataclass(frozen=True)
class SealedGroundTruth:
    """Ground truth that must only be opened by evaluation code."""

    coefficients: Mapping[str, np.ndarray]
    inputs: Mapping[str, np.ndarray]
    clean_states: Mapping[str, np.ndarray]
    anchors: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class HiddenInputDataset:
    """Observed and separately sealed parts of one fixed dataset."""

    observed: ObservedTrajectories
    sealed: SealedGroundTruth
    manifest: Mapping[str, object]
    cache_dir: Path


def evaluate_fourier_numpy(
    coefficients: np.ndarray,
    times: np.ndarray,
    frequencies: np.ndarray = DEFAULT_FREQUENCIES,
) -> np.ndarray:
    """Evaluate trial-specific Fourier coefficients at arbitrary times."""
    coefficients = np.asarray(coefficients, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    harmonic_count = frequencies.size
    if coefficients.shape[-1] != 2 * harmonic_count:
        raise ValueError("Fourier coefficient count does not match frequencies")
    basis_cos = np.cos(times[..., None] * frequencies)
    basis_sin = np.sin(times[..., None] * frequencies)
    a = coefficients[..., :harmonic_count]
    b = coefficients[..., harmonic_count:]
    while a.ndim < basis_cos.ndim:
        a = np.expand_dims(a, axis=-2)
        b = np.expand_dims(b, axis=-2)
    return np.sum(a * basis_cos + b * basis_sin, axis=-1)


def _latin_hypercube_anchors(count: int, seed: int) -> np.ndarray:
    design = qmc.LatinHypercube(d=2, seed=seed).random(count)
    return qmc.scale(design, [-2.0, -2.0], [2.0, 2.0])


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".npz"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _simulate_all(
    initial_states: np.ndarray,
    coefficients: np.ndarray,
    times: np.ndarray,
    frequencies: np.ndarray,
    *,
    input_gain: float,
    cubic: bool,
    method: str,
    rtol: float,
    atol: float,
) -> np.ndarray:
    trial_count = initial_states.shape[0]

    def rhs(time: float, flat_state: np.ndarray) -> np.ndarray:
        state = flat_state.reshape(trial_count, 2)
        forcing = evaluate_fourier_numpy(coefficients, np.asarray(time), frequencies)
        q = state[:, 0]
        v = state[:, 1]
        q_term = q - q**3 if cubic else -q
        derivative = np.stack((v, q_term - 0.2 * v + input_gain * forcing), axis=-1)
        return derivative.reshape(-1)

    solution = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        initial_states.reshape(-1),
        t_eval=times,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"Ground-truth integration failed: {solution.message}")
    return solution.y.T.reshape(times.size, trial_count, 2).transpose(1, 0, 2)


def _dataset_manifest(config: Mapping[str, object]) -> dict[str, object]:
    frequencies = [float(value) for value in config["frequencies"]]
    return {
        "system": str(config.get("system", "linear")),
        "data_seed": int(config["data_seed"]),
        "anchor_counts": {"train": 32, "val": 8, "test": 8},
        "drives_per_anchor": int(config["drives_per_anchor"]),
        "frequencies": frequencies,
        "coefficient_std": float(config["coefficient_std"]),
        "duration": float(config["duration"]),
        "points_per_period": int(config["points_per_period"]),
        "solver": str(config["solver"]),
        "rtol": float(config["rtol"]),
        "atol": float(config["atol"]),
        "input_gain": float(config["input_gain"]),
        "observation_noise": float(config["observation_noise"]),
    }


def generate_hidden_input_dataset(
    config: Mapping[str, object],
    cache_root: str | Path,
) -> HiddenInputDataset:
    """Generate or load the fixed 32/8/8-anchor hidden-input dataset.

    Physical observations and sealed forcing truth are written to distinct files.
    Every simulation and noise input participates in the cache digest.
    """
    manifest = _dataset_manifest(config)
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    cache_dir = Path(cache_root) / digest
    observed_path = cache_dir / "observed.npz"
    truth_path = cache_dir / "sealed_ground_truth.npz"
    manifest_path = cache_dir / "manifest.json"

    if observed_path.exists() and truth_path.exists() and manifest_path.exists():
        observed_npz = np.load(observed_path)
        truth_npz = np.load(truth_path)
        split_names = ("train", "val", "test")
        observed = ObservedTrajectories(
            times=observed_npz["times"],
            states={name: observed_npz[f"states_{name}"] for name in split_names},
            nominal_noise=float(observed_npz["nominal_noise"]),
            scaled_noise=float(observed_npz["scaled_noise"]),
        )
        sealed = SealedGroundTruth(
            coefficients={name: truth_npz[f"coefficients_{name}"] for name in split_names},
            inputs={name: truth_npz[f"inputs_{name}"] for name in split_names},
            clean_states={name: truth_npz[f"clean_states_{name}"] for name in split_names},
            anchors={name: truth_npz[f"anchors_{name}"] for name in split_names},
        )
        return HiddenInputDataset(observed, sealed, manifest, cache_dir)

    data_seed = int(config["data_seed"])
    rng = np.random.default_rng(data_seed)
    frequencies = np.asarray(config["frequencies"], dtype=np.float64)
    drives_per_anchor = int(config["drives_per_anchor"])
    anchor_counts = {"train": 32, "val": 8, "test": 8}
    anchors_all = _latin_hypercube_anchors(sum(anchor_counts.values()), data_seed)
    anchor_offsets = {"train": (0, 32), "val": (32, 40), "test": (40, 48)}
    anchors = {
        name: anchors_all[start:stop]
        for name, (start, stop) in anchor_offsets.items()
    }
    coefficients: dict[str, np.ndarray] = {}
    initial_states: dict[str, np.ndarray] = {}
    for name, count in anchor_counts.items():
        coefficients[name] = rng.normal(
            0.0,
            float(config["coefficient_std"]),
            size=(count * drives_per_anchor, 2 * frequencies.size),
        )
        initial_states[name] = np.repeat(anchors[name], drives_per_anchor, axis=0)

    points_per_period = int(config["points_per_period"])
    duration = float(config["duration"])
    observation_count = int(round(duration / (2 * np.pi) * points_per_period)) + 1
    times = np.linspace(0.0, duration, observation_count, dtype=np.float64)
    clean_states = {
        name: _simulate_all(
            initial_states[name],
            coefficients[name],
            times,
            frequencies,
            input_gain=float(config["input_gain"]),
            cubic=str(config.get("system", "linear")) == "duffing",
            method=str(config["solver"]),
            rtol=float(config["rtol"]),
            atol=float(config["atol"]),
        )
        for name in anchor_counts
    }
    inputs = {
        name: evaluate_fourier_numpy(coefficients[name], times[None, :], frequencies)
        for name in anchor_counts
    }

    nominal_noise = float(config["observation_noise"])
    scale_factor = float(
        np.linalg.norm(clean_states["train"], axis=-1).mean() / np.sqrt(2.0)
    )
    scaled_noise = nominal_noise * scale_factor
    noise_rng = np.random.default_rng(data_seed + 100_003)
    observed_states = {
        name: values
        + noise_rng.normal(0.0, scaled_noise, size=values.shape)
        if scaled_noise > 0
        else values.copy()
        for name, values in clean_states.items()
    }

    _atomic_savez(
        observed_path,
        times=times,
        nominal_noise=np.asarray(nominal_noise),
        scaled_noise=np.asarray(scaled_noise),
        **{f"states_{name}": value for name, value in observed_states.items()},
    )
    _atomic_savez(
        truth_path,
        **{f"coefficients_{name}": value for name, value in coefficients.items()},
        **{f"inputs_{name}": value for name, value in inputs.items()},
        **{f"clean_states_{name}": value for name, value in clean_states.items()},
        **{f"anchors_{name}": value for name, value in anchors.items()},
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_manifest = cache_dir / f".{manifest_path.name}.{os.getpid()}.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary_manifest, manifest_path)
    return HiddenInputDataset(
        ObservedTrajectories(times, observed_states, nominal_noise, scaled_noise),
        SealedGroundTruth(coefficients, inputs, clean_states, anchors),
        manifest,
        cache_dir,
    )

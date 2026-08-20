"""Local evaluation and plotting helpers for the Figure 4 reproduction notebooks.

The helpers deliberately load checkpoints from the repository rather than downloading
them from W&B.  Evaluation uses the independent, clean eight-trajectory test set
(seed 43) prepared for the autonomous benchmark.
"""

from __future__ import annotations

import gc
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from JacobianODE.jacobians.analysis import compute_lyaps
from JacobianODE.jacobians.core import initialize_config
from JacobianODE.jacobians.data import (
    create_heldout_test_dataloader,
    make_heldout_test_trajectories,
)
from JacobianODE.jacobians.training import make_model


def find_repo_root(start: Path | None = None) -> Path:
    """Find the repository root from a notebook or repository working directory."""
    candidates = [Path(start or Path.cwd()).resolve(), Path(__file__).resolve()]
    for candidate in candidates:
        for parent in (candidate, *candidate.parents):
            if (parent / "JacobianODE").is_dir() and (
                parent / "Characterizing_control_bw_interacting_subsystems.pdf"
            ).is_file():
                return parent
    raise FileNotFoundError("Could not locate the JacobianODE_time repository root")


REPO_ROOT = find_repo_root()
OUTPUT_ROOT = REPO_ROOT / "outputs" / "autonomous_benchmark"
TRAIN_ROOT = OUTPUT_ROOT / "training" / "jacobianode"
DATA_ROOT = OUTPUT_ROOT / "data"
RESULTS_ROOT = OUTPUT_ROOT / "evaluation" / "figure4"
PANEL_ROOT = RESULTS_ROOT / "panels"
CACHE_ROOT = RESULTS_ROOT / "cache"

NOISES = (0.01, 0.05, 0.10)
SEEDS = tuple(range(5))
SYSTEMS = {
    "lorenz": {"label": "Lorenz", "dimension": 3},
    "lorenz96_64": {"label": "Lorenz–96 (64D)", "dimension": 64},
}

COLORS = {
    "jacobianode": "#e52986",
    "neuralode": "#aabde0",
    "weighted": "#f4ad72",
    "truth": "#2f302e",
}


def configure_notebook() -> torch.device:
    """Apply the shared paper-like style and report the selected device."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-matplotlib-cache")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "font.size": 10,
        }
    )
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _noise_dir(noise: float) -> str:
    return f"noise_{noise:.2f}"


def seed_dir(system: str, noise: float, seed: int) -> Path:
    return TRAIN_ROOT / system / _noise_dir(noise) / f"seed_{seed}"


def latest_checkpoint(system: str, noise: float, seed: int) -> Path:
    """Return the newest normal-validation checkpoint, including any retry run."""
    paths = list(
        seed_dir(system, noise, seed).glob(
            "artifacts/JacobianODE-autonomous-benchmark/*/checkpoints/epoch=*-step=*.ckpt"
        )
    )
    if not paths:
        raise FileNotFoundError(
            f"No primary checkpoint for {system}, noise={noise:.2f}, seed={seed}"
        )
    return max(paths, key=lambda path: path.stat().st_mtime)


def checkpoint_inventory(systems: Iterable[str] = SYSTEMS) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for system in systems:
        for noise in NOISES:
            for seed in SEEDS:
                try:
                    checkpoint = latest_checkpoint(system, noise, seed)
                except FileNotFoundError:
                    checkpoint = None
                rows.append(
                    {
                        "system": system,
                        "noise": noise,
                        "seed": seed,
                        "checkpoint": str(checkpoint) if checkpoint else None,
                        "run_id": checkpoint.parents[1].name if checkpoint else None,
                    }
                )
    return rows


def assert_complete_inventory(system: str) -> None:
    missing = [
        row
        for row in checkpoint_inventory([system])
        if row["checkpoint"] is None
    ]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")


@dataclass
class LoadedRun:
    system: str
    noise: float
    seed: int
    cfg: Any
    eq: Any
    values: np.ndarray
    dt: float
    model: Any
    checkpoint: Path
    device: torch.device


def load_run(
    system: str,
    noise: float,
    seed: int,
    device: torch.device | str | None = None,
) -> LoadedRun:
    """Reconstruct a trained model from its saved Hydra config and local checkpoint."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_root = seed_dir(system, noise, seed)
    cfg = OmegaConf.load(run_root / "hydra" / ".hydra" / "config.yaml")
    cfg = initialize_config(cfg)
    cfg.data.cache_dir = str(DATA_ROOT)

    eq, solution, dt = make_heldout_test_trajectories(
        cfg, save_dir=str(DATA_ROOT), verbose=False
    )
    model = make_model(
        cfg,
        float(dt),
        eq=eq,
        save_dir=str(RESULTS_ROOT),
        mu=0.0,
        sigma=1.0,
        verbose=False,
    )
    checkpoint = latest_checkpoint(system, noise, seed)
    checkpoint_data = torch.load(
        checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    model.load_state_dict(checkpoint_data["state_dict"])
    model.eval().to(device)
    return LoadedRun(
        system=system,
        noise=noise,
        seed=seed,
        cfg=cfg,
        eq=eq,
        values=np.asarray(solution["values"]),
        dt=float(dt),
        model=model,
        checkpoint=checkpoint,
        device=device,
    )


def release_run(run: LoadedRun) -> None:
    run.model.to("cpu")
    del run
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".npz", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, **arrays)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _forecast_cache_path(
    system: str, noise: float, seed: int, max_windows: int | None
) -> Path:
    suffix = "all" if max_windows is None else str(max_windows)
    return (
        CACHE_ROOT
        / "forecast"
        / system
        / f"noise_{noise:.2f}_seed_{seed}_windows_{suffix}.json"
    )


def evaluate_forecast_run(
    system: str,
    noise: float,
    seed: int,
    *,
    max_windows: int | None = None,
    force: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate the ten novel prediction steps on clean held-out windows."""
    cache_path = _forecast_cache_path(system, noise, seed, max_windows)
    if cache_path.exists() and not force:
        return _read_json(cache_path)

    run = load_run(system, noise, seed, device=device)
    loader, _ = create_heldout_test_dataloader(
        run.cfg,
        run.values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=run.device.type == "cuda",
    )
    init_steps = int(run.cfg.training.lightning.jacobianODEint_kwargs.traj_init_steps)

    squared_error = 0.0
    true_sum = 0.0
    true_square_sum = 0.0
    n_values = 0
    n_windows = 0

    with torch.inference_mode():
        for batch in loader:
            if max_windows is not None and n_windows >= max_windows:
                break
            if max_windows is not None:
                batch = batch[: max_windows - n_windows]
            batch = batch.to(run.device, non_blocking=True)
            result = run.model.trajectory_model_step(
                batch,
                alpha_teacher_forcing=0.0,
                obs_noise_scale=0.0,
                direct=True,
                verbose=False,
            )
            truth = batch[:, init_steps:, :]
            prediction = result["outputs"][:, init_steps:, :]
            difference = prediction - truth
            squared_error += difference.square().sum().item()
            true_sum += truth.sum().item()
            true_square_sum += truth.square().sum().item()
            n_values += truth.numel()
            n_windows += truth.shape[0]

    denominator = true_square_sum - (true_sum * true_sum / n_values)
    payload = {
        "system": system,
        "noise": noise,
        "seed": seed,
        "mse": squared_error / n_values,
        "r2": 1.0 - squared_error / denominator,
        "n_windows": n_windows,
        "n_prediction_steps": int(run.cfg.data.train_test_params.seq_length)
        - init_steps,
        "checkpoint": str(run.checkpoint.relative_to(REPO_ROOT)),
    }
    _write_json(cache_path, payload)
    release_run(run)
    return payload


def evaluate_forecast_panel(
    system: str,
    *,
    max_windows: int | None = None,
    force: bool = False,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    assert_complete_inventory(system)
    return [
        evaluate_forecast_run(
            system,
            noise,
            seed,
            max_windows=max_windows,
            force=force,
            device=device,
        )
        for noise in NOISES
        for seed in SEEDS
    ]


def _jacobian_cache_path(system: str, noise: float, seed: int) -> Path:
    return CACHE_ROOT / "jacobian" / system / f"noise_{noise:.2f}_seed_{seed}.json"


def _true_jacobians(eq: Any, states: torch.Tensor) -> torch.Tensor:
    states_np = states.detach().cpu().numpy()
    times = np.zeros(states_np.shape[0], dtype=states_np.dtype)
    values = eq.jac(states_np, times)
    return torch.as_tensor(values, dtype=torch.float32)


def evaluate_jacobian_run(
    system: str,
    noise: float,
    seed: int,
    *,
    state_batch_size: int = 256,
    force: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Compare predicted and analytical Jacobians over all clean held-out states."""
    cache_path = _jacobian_cache_path(system, noise, seed)
    if cache_path.exists() and not force:
        return _read_json(cache_path)

    run = load_run(system, noise, seed, device=device)
    states = torch.as_tensor(run.values, dtype=torch.float32).reshape(
        -1, run.values.shape[-1]
    )
    squared_error = 0.0
    true_sum = 0.0
    true_square_sum = 0.0
    frobenius_sum = 0.0
    n_entries = 0
    n_states = 0

    with torch.inference_mode():
        for start in range(0, len(states), state_batch_size):
            state_batch = states[start : start + state_batch_size]
            truth = _true_jacobians(run.eq, state_batch).to(run.device)
            prediction = run.model.compute_jacobians(state_batch.to(run.device))
            difference = prediction - truth
            squared_error += difference.square().sum().item()
            true_sum += truth.sum().item()
            true_square_sum += truth.square().sum().item()
            frobenius_sum += torch.linalg.matrix_norm(
                difference, ord="fro", dim=(-2, -1)
            ).sum().item()
            n_entries += truth.numel()
            n_states += truth.shape[0]

    denominator = true_square_sum - (true_sum * true_sum / n_entries)
    payload = {
        "system": system,
        "noise": noise,
        "seed": seed,
        "mse": squared_error / n_entries,
        "r2": 1.0 - squared_error / denominator,
        "mean_frobenius_error": frobenius_sum / n_states,
        "n_states": n_states,
        "checkpoint": str(run.checkpoint.relative_to(REPO_ROOT)),
    }
    _write_json(cache_path, payload)
    release_run(run)
    return payload


def evaluate_jacobian_panel(
    system: str,
    *,
    state_batch_size: int = 256,
    force: bool = False,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    assert_complete_inventory(system)
    return [
        evaluate_jacobian_run(
            system,
            noise,
            seed,
            state_batch_size=state_batch_size,
            force=force,
            device=device,
        )
        for noise in NOISES
        for seed in SEEDS
    ]


def _lyapunov_truth_path(system: str) -> Path:
    return CACHE_ROOT / "lyapunov" / system / "ground_truth.npz"


def _lyapunov_run_path(system: str, noise: float, seed: int) -> Path:
    return CACHE_ROOT / "lyapunov" / system / f"noise_{noise:.2f}_seed_{seed}.npz"


def _ground_truth_lyapunov(run: LoadedRun, force: bool = False) -> np.ndarray:
    path = _lyapunov_truth_path(run.system)
    if path.exists() and not force:
        return np.load(path)["spectra"]

    spectra = []
    for trajectory in run.values:
        states = torch.as_tensor(trajectory, dtype=torch.float32)
        continuous = _true_jacobians(run.eq, states).to(run.device)
        discrete = torch.linalg.matrix_exp(continuous * run.dt)
        spectrum = compute_lyaps(discrete, dt=run.dt, verbose=False)
        spectra.append(spectrum.detach().cpu().numpy())
    values = np.stack(spectra)
    _write_npz(path, spectra=values)
    return values


def evaluate_lyapunov_run(
    system: str,
    noise: float,
    seed: int,
    *,
    state_batch_size: int = 256,
    force: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, np.ndarray]:
    """Estimate one spectrum per held-out trajectory for one trained network."""
    path = _lyapunov_run_path(system, noise, seed)
    if path.exists() and not force:
        loaded = np.load(path)
        return {key: loaded[key] for key in loaded.files}

    run = load_run(system, noise, seed, device=device)
    truth = _ground_truth_lyapunov(run, force=force)
    predicted_spectra = []
    with torch.inference_mode():
        for trajectory in run.values:
            states = torch.as_tensor(trajectory, dtype=torch.float32)
            chunks = []
            for start in range(0, len(states), state_batch_size):
                chunks.append(
                    run.model.compute_jacobians(
                        states[start : start + state_batch_size].to(run.device)
                    )
                )
            continuous = torch.cat(chunks, dim=0)
            discrete = torch.linalg.matrix_exp(continuous * run.dt)
            spectrum = compute_lyaps(discrete, dt=run.dt, verbose=False)
            predicted_spectra.append(spectrum.detach().cpu().numpy())
            del continuous, discrete
    predicted = np.stack(predicted_spectra)
    _write_npz(path, predicted=predicted, truth=truth)
    release_run(run)
    return {"predicted": predicted, "truth": truth}


def evaluate_lyapunov_panel(
    system: str,
    *,
    state_batch_size: int = 256,
    force: bool = False,
    device: torch.device | str | None = None,
) -> dict[float, dict[str, np.ndarray]]:
    assert_complete_inventory(system)
    result: dict[float, dict[str, np.ndarray]] = {}
    for noise in NOISES:
        seed_spectra = []
        truth = None
        for seed in SEEDS:
            run_result = evaluate_lyapunov_run(
                system,
                noise,
                seed,
                state_batch_size=state_batch_size,
                force=force,
                device=device,
            )
            seed_spectra.append(run_result["predicted"].mean(axis=0))
            truth = run_result["truth"]
        result[noise] = {
            "predicted_by_seed": np.stack(seed_spectra),
            "truth_by_trajectory": np.asarray(truth),
        }
    return result


def forecast_segments(
    system: str,
    noise: float = 0.05,
    seed: int = 0,
    *,
    max_forecasts: int = 160,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray, Path]:
    """Return clean trajectories and selected 10-step forecast segments."""
    run = load_run(system, noise, seed, device=device)
    loader, _ = create_heldout_test_dataloader(
        run.cfg,
        run.values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=run.device.type == "cuda",
    )
    windows = loader.dataset.sequence
    indices = np.linspace(0, len(windows) - 1, max_forecasts, dtype=int)
    selected = windows[indices]
    init_steps = int(run.cfg.training.lightning.jacobianODEint_kwargs.traj_init_steps)
    segments = []
    with torch.inference_mode():
        for start in range(0, len(selected), int(run.cfg.training.batch_size)):
            batch = selected[start : start + int(run.cfg.training.batch_size)].to(
                run.device
            )
            output = run.model.trajectory_model_step(
                batch,
                alpha_teacher_forcing=0.0,
                obs_noise_scale=0.0,
                direct=True,
                verbose=False,
            )["outputs"]
            segment = torch.cat(
                [batch[:, init_steps - 1 : init_steps, :], output[:, init_steps:, :]],
                dim=1,
            )
            segments.append(segment.detach().cpu().numpy())
    checkpoint = run.checkpoint
    values = run.values.copy()
    release_run(run)
    return values, np.concatenate(segments), checkpoint


def plot_state_space_panel(
    system: str,
    noise: float = 0.05,
    seed: int = 0,
    *,
    max_forecasts: int = 160,
    device: torch.device | str | None = None,
) -> tuple[plt.Figure, Any, Path]:
    trajectories, segments, checkpoint = forecast_segments(
        system,
        noise,
        seed,
        max_forecasts=max_forecasts,
        device=device,
    )
    figure = plt.figure(figsize=(4.2, 3.7))
    axis = figure.add_subplot(111, projection="3d")

    if system == "lorenz":
        for trajectory in trajectories:
            axis.plot(*trajectory[:, :3].T, color=COLORS["truth"], lw=0.45, alpha=0.38)
        for segment in segments:
            axis.plot(*segment[:, :3].T, color=COLORS["jacobianode"], lw=0.9, alpha=0.75)
        axis.view_init(elev=20, azim=-55)
    elif system == "lorenz96_64":
        from sklearn.manifold import SpectralEmbedding

        truth_points = trajectories[:, ::4, :].reshape(-1, trajectories.shape[-1])
        segment_points = segments.reshape(-1, segments.shape[-1])
        joined = np.concatenate([truth_points, segment_points], axis=0)
        embedded = SpectralEmbedding(
            n_components=3,
            n_neighbors=15,
            affinity="nearest_neighbors",
            random_state=0,
        ).fit_transform(joined)
        truth_embedded = embedded[: len(truth_points)]
        segment_embedded = embedded[len(truth_points) :].reshape(
            len(segments), segments.shape[1], 3
        )
        axis.scatter(
            *truth_embedded.T,
            s=1.0,
            color=COLORS["truth"],
            alpha=0.30,
            rasterized=True,
        )
        for segment in segment_embedded:
            axis.plot(*segment.T, color=COLORS["jacobianode"], lw=0.75, alpha=0.72)
        axis.view_init(elev=18, azim=-65)
    else:
        raise KeyError(f"No state-space panel specification for {system}")

    axis.set_axis_off()
    axis.set_title(
        f"{SYSTEMS[system]['label']} · 10-step forecasts\n"
        f"trained with {noise * 100:.0f}% noise, seed {seed}"
    )
    figure.tight_layout()
    return figure, axis, checkpoint


def _metric_summary(
    records: list[dict[str, Any]], key: str
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    samples = [
        np.asarray([row[key] for row in records if np.isclose(row["noise"], noise)])
        for noise in NOISES
    ]
    return (
        np.asarray([values.mean() for values in samples]),
        np.asarray([values.std(ddof=1) for values in samples]),
        samples,
    )


def plot_accuracy_panel(
    records: list[dict[str, Any]], system: str, *, kind: str
) -> tuple[plt.Figure, np.ndarray]:
    if kind not in {"forecast", "jacobian"}:
        raise ValueError("kind must be 'forecast' or 'jacobian'")
    figure, axes = plt.subplots(2, 1, figsize=(4.0, 4.5), sharex=True)
    x = np.arange(len(NOISES))
    for axis, metric, label in zip(axes, ("mse", "r2"), ("MSE", r"$R^2$")):
        means, deviations, samples = _metric_summary(records, metric)
        axis.bar(
            x,
            means,
            yerr=deviations,
            width=0.58,
            capsize=3,
            color=COLORS["jacobianode"],
            label="JacobianODE",
        )
        for index, values in enumerate(samples):
            offsets = np.linspace(-0.10, 0.10, len(values))
            axis.scatter(
                index + offsets,
                values,
                s=13,
                color="white",
                edgecolor=COLORS["truth"],
                linewidth=0.45,
                zorder=3,
            )
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.18)
    axes[-1].set_xticks(x, [f"{noise * 100:.0f}%" for noise in NOISES])
    axes[-1].set_xlabel("Observation noise used for training")
    axes[0].set_title(
        f"{SYSTEMS[system]['label']} · "
        f"{'10-step trajectory prediction' if kind == 'forecast' else 'Jacobian estimation'}"
    )
    axes[0].legend(frameon=False)
    figure.tight_layout()
    return figure, axes


def plot_lyapunov_panel(
    spectra: dict[float, dict[str, np.ndarray]], system: str
) -> tuple[plt.Figure, np.ndarray]:
    figure, axes = plt.subplots(1, 3, figsize=(8.2, 2.7), sharey=True)
    for axis, noise in zip(axes, NOISES):
        predicted = spectra[noise]["predicted_by_seed"]
        truth = spectra[noise]["truth_by_trajectory"].mean(axis=0)
        mean = predicted.mean(axis=0)
        deviation = predicted.std(axis=0, ddof=1)
        exponent = np.arange(1, len(mean) + 1)
        axis.plot(exponent, truth, color=COLORS["truth"], lw=2.1, label="Ground truth")
        axis.plot(
            exponent,
            mean,
            color=COLORS["jacobianode"],
            lw=2.1,
            label="JacobianODE",
        )
        axis.fill_between(
            exponent,
            mean - deviation,
            mean + deviation,
            color=COLORS["jacobianode"],
            alpha=0.18,
            linewidth=0,
        )
        axis.axhline(0, color="0.7", lw=0.7)
        axis.set_title(f"{noise * 100:.0f}% noise")
        axis.set_xlabel("Lyapunov exponent #")
    axes[0].set_ylabel("Exponent")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(f"{SYSTEMS[system]['label']} · Lyapunov spectrum", y=1.02)
    figure.tight_layout()
    return figure, axes


def save_panel(figure: plt.Figure, panel: str) -> dict[str, Path]:
    PANEL_ROOT.mkdir(parents=True, exist_ok=True)
    paths = {
        "png": PANEL_ROOT / f"panel_{panel.upper()}.png",
        "svg": PANEL_ROOT / f"panel_{panel.upper()}.svg",
    }
    figure.savefig(paths["png"], bbox_inches="tight", facecolor="white")
    figure.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    return paths


def checkpoint_epoch(path: Path) -> int | None:
    match = re.search(r"epoch=(\d+)", path.name)
    return int(match.group(1)) if match else None

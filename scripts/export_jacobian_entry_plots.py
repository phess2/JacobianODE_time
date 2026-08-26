"""Export analytical-versus-estimated plots for every augmented Jacobian entry."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-jacobian-entry-plots-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-jacobian-entry-plots-cache")

import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.forced_duffing_diagnostics import (
    NOISE_LEVELS,
    RUN_NUMBERS,
    discover_final_checkpoints,
)
from JacobianODE.jacobians.nonautonomous import save_jacobian_entry_comparison
from JacobianODE.jacobians.training import make_model


def _predict(
    model: torch.nn.Module,
    values: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    flat = torch.as_tensor(
        values.reshape(-1, values.shape[-1]),
        dtype=next(model.parameters()).dtype,
        device=device,
    )
    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, flat.shape[0], batch_size):
            predictions.append(
                model.compute_jacobians(flat[start : start + batch_size]).cpu()
            )
    return torch.cat(predictions).numpy().reshape(*values.shape[:-1], 3, 3)


def _truth(equation: Any, values: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1, values.shape[-1])
    return np.asarray(equation.jac(flat, np.arange(flat.shape[0]))).reshape(
        *values.shape[:-1], values.shape[-1], values.shape[-1]
    )


def _relative(path: Path, repository_root: Path) -> str:
    return str(path.resolve().relative_to(repository_root.resolve()))


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def export_duffing_family(
    *,
    repository_root: Path,
    final_root: Path,
    experiment_config: str,
    device: torch.device,
    batch_size: int,
    trajectory_count: int,
) -> list[dict[str, Any]]:
    """Export every run and across-initialization summary for one Duffing family."""
    base_cfg = initialize_config(load_config(overrides=[f"+experiment={experiment_config}"]))
    checkpoints = discover_final_checkpoints(
        final_root,
        artifact_project=str(base_cfg.wandb_project),
    )
    records: list[dict[str, Any]] = []
    for condition_name in base_cfg.evaluation.test_conditions:
        condition_cfg = base_cfg.evaluation.test_conditions[condition_name]
        equation, solution, dt = make_heldout_test_trajectories(
            base_cfg,
            save_dir=base_cfg.data.cache_dir,
            heldout_config=condition_cfg,
            verbose=False,
        )
        values = np.asarray(solution["values"][:trajectory_count])
        truth = _truth(equation, values)
        for noise in NOISE_LEVELS:
            ensemble = []
            for run_number in RUN_NUMBERS:
                cfg = initialize_config(
                    load_config(
                        overrides=[
                            f"+experiment={experiment_config}",
                            f"data.postprocessing.obs_noise={noise}",
                            f"training.run_number={run_number}",
                        ]
                    )
                )
                seed_everything(int(cfg.data.flow.random_state + run_number))
                model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
                checkpoint_path = checkpoints[(noise, run_number)]
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=False
                )
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                model.to(device)
                prediction = _predict(
                    model,
                    values,
                    device=device,
                    batch_size=batch_size,
                )
                ensemble.append(prediction)
                output_path = (
                    final_root
                    / f"noise_{noise}"
                    / f"seed_{run_number}"
                    / "diagnostics"
                    / "jacobian_entries"
                    / f"{condition_name}.png"
                )
                save_jacobian_entry_comparison(
                    values,
                    truth,
                    prediction,
                    output_path,
                    title=(
                        f"{equation.name}: analytical vs estimated Jacobian entries\n"
                        f"noise={noise}, run={run_number}, condition={condition_name}"
                    ),
                )
                records.append(
                    {
                        "experiment_config": experiment_config,
                        "noise": noise,
                        "run_number": run_number,
                        "condition": condition_name,
                        "checkpoint": _relative(checkpoint_path, repository_root),
                        "plot": _relative(output_path, repository_root),
                    }
                )
                del model, checkpoint, prediction
            ensemble_path = (
                final_root
                / "jacobian_entry_plots"
                / f"noise_{noise}"
                / f"{condition_name}_ensemble.png"
            )
            save_jacobian_entry_comparison(
                values,
                truth,
                np.stack(ensemble),
                ensemble_path,
                title=(
                    f"{equation.name}: analytical vs estimated Jacobian entries\n"
                    f"noise={noise}, five-run ensemble, condition={condition_name}"
                ),
            )
            records.append(
                {
                    "experiment_config": experiment_config,
                    "noise": noise,
                    "run_numbers": list(RUN_NUMBERS),
                    "condition": condition_name,
                    "plot": _relative(ensemble_path, repository_root),
                }
            )
    return records


def export_linear(
    *,
    repository_root: Path,
    final_root: Path,
    experiment_config: str,
    title: str,
    device: torch.device,
    batch_size: int,
    trajectory_count: int,
) -> list[dict[str, Any]]:
    """Export one completed clean linear-forced experiment."""
    cfg = initialize_config(load_config(overrides=[f"+experiment={experiment_config}"]))
    condition_name = "clean_heldout"
    condition_cfg = cfg.evaluation.test_conditions[condition_name]
    equation, solution, dt = make_heldout_test_trajectories(
        cfg,
        save_dir=cfg.data.cache_dir,
        heldout_config=condition_cfg,
        verbose=False,
    )
    values = np.asarray(solution["values"][:trajectory_count])
    truth = _truth(equation, values)
    seed_directory = f"seed_{cfg.training.run_number}"
    results_path = final_root / seed_directory / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    run_id = str(results["wandb"]["run_id"])
    project = str(results["wandb"]["project"])
    candidates = sorted(
        final_root.glob(
            f"{seed_directory}/artifacts/{project}/{run_id}/checkpoints/epoch=*.ckpt"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one authoritative checkpoint for {experiment_config}; "
            f"found {len(candidates)}"
        )
    checkpoint_path = candidates[0]
    seed_everything(int(cfg.data.flow.random_state + cfg.training.run_number))
    model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    prediction = _predict(model, values, device=device, batch_size=batch_size)
    output_path = (
        final_root
        / seed_directory
        / "diagnostics"
        / "jacobian_entries"
        / "clean_heldout.png"
    )
    save_jacobian_entry_comparison(
        values,
        truth,
        prediction,
        output_path,
        title=(
            f"{title}: analytical vs estimated Jacobian entries\n"
            f"noise=0.0, run={cfg.training.run_number}, condition=clean_heldout"
        ),
    )
    return [
        {
            "experiment_config": experiment_config,
            "noise": 0.0,
            "run_number": int(cfg.training.run_number),
            "wandb_run_id": run_id,
            "condition": condition_name,
            "checkpoint": _relative(checkpoint_path, repository_root),
            "plot": _relative(output_path, repository_root),
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--families",
        nargs="+",
        choices=(
            "duffing_phases",
            "duffing_fixed_phase",
            "linear",
            "linear_short_resets",
            "linear_short_resets_training_noise",
        ),
        default=(
            "duffing_phases",
            "duffing_fixed_phase",
            "linear",
            "linear_short_resets",
            "linear_short_resets_training_noise",
        ),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--trajectory-count",
        type=int,
        default=1,
        help="Number of clean held-out trajectories included in each plot and panel RMSE",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.trajectory_count <= 0 or args.trajectory_count > 8:
        parser.error("--trajectory-count must be in [1, 8]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    repository_root = Path(__file__).resolve().parents[1]
    records: list[dict[str, Any]] = []
    if "duffing_phases" in args.families:
        records.extend(
            export_duffing_family(
                repository_root=repository_root,
                final_root=repository_root / "outputs/nonautonomous_duffing/final",
                experiment_config="forced_duffing_final",
                device=torch.device(args.device),
                batch_size=args.batch_size,
                trajectory_count=args.trajectory_count,
            )
        )
    if "duffing_fixed_phase" in args.families:
        records.extend(
            export_duffing_family(
                repository_root=repository_root,
                final_root=repository_root
                / "outputs/nonautonomous_duffing_paper_match/final",
                experiment_config="forced_duffing_paper_final",
                device=torch.device(args.device),
                batch_size=args.batch_size,
                trajectory_count=args.trajectory_count,
            )
        )
    if "linear" in args.families:
        records.extend(
            export_linear(
                repository_root=repository_root,
                final_root=repository_root / "outputs/linear_forced_oscillator/baseline",
                experiment_config="linear_forced_baseline",
                title="Linear forced oscillator baseline",
                device=torch.device(args.device),
                batch_size=args.batch_size,
                trajectory_count=args.trajectory_count,
            )
        )
    if "linear_short_resets" in args.families:
        records.extend(
            export_linear(
                repository_root=repository_root,
                final_root=repository_root
                / "outputs/linear_forced_oscillator/short_resets",
                experiment_config="linear_forced_short_resets",
                title="Linear forced oscillator with independent short resets",
                device=torch.device(args.device),
                batch_size=args.batch_size,
                trajectory_count=args.trajectory_count,
            )
        )
    if "linear_short_resets_training_noise" in args.families:
        records.extend(
            export_linear(
                repository_root=repository_root,
                final_root=repository_root
                / "outputs/linear_forced_oscillator/short_resets_training_noise_0.05",
                experiment_config="linear_forced_short_resets_training_noise",
                title=(
                    "Linear forced oscillator with independent short resets "
                    "and 5% physical-state training perturbation"
                ),
                device=torch.device(args.device),
                batch_size=args.batch_size,
                trajectory_count=args.trajectory_count,
            )
        )
    manifest_path = repository_root / "outputs/jacobian_entry_plots_manifest.json"
    _write_manifest(
        manifest_path,
        {
            "schema_version": 1,
            "description": (
                "Each panel overlays the analytical Jacobian entry and model estimate for "
                f"{args.trajectory_count} clean held-out trajectory(s); panel RMSE uses the "
                "same supplied trajectories."
            ),
            "records": records,
        },
    )
    print(json.dumps({"manifest": str(manifest_path), "plot_count": len(records)}, indent=2))


if __name__ == "__main__":
    main()

"""Apply the paper's C1/C2/C3 lambda-selection procedure to a Duffing sweep."""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from JacobianODE.jacobians.core import initialize_config, seed_everything
from JacobianODE.jacobians.data import create_dataloaders, make_trajectories, postprocess_data
from JacobianODE.jacobians.training import make_model
from JacobianODE.jacobians.tuning.criteria import (
    DiagnosticMetrics,
    compute_all_diagnostics,
    compute_persistence_baseline,
    fails_eigenvalue_criterion,
    fails_loop_closure_criterion,
    fails_one_step_criterion,
)
from JacobianODE.jacobians.tuning.selection import select_best_model
from JacobianODE.jacobians.tuning.sweep import DEFAULT_LAMBDA_LOOP_VALUES


def _completed_run(run_dir: Path) -> tuple[str, Path, dict[str, object]]:
    """Return the most recent locally complete W&B run and its checkpoint."""
    candidates: list[tuple[float, str, Path, dict[str, object]]] = []
    for summary_path in run_dir.glob("artifacts/wandb/run-*/files/wandb-summary.json"):
        wandb_dir = summary_path.parents[1]
        run_id = wandb_dir.name.rsplit("-", 1)[-1]
        checkpoints = sorted(
            Path(path)
            for path in glob.glob(
                str(run_dir / f"artifacts/*/{run_id}/checkpoints/epoch=*.ckpt")
            )
        )
        if len(checkpoints) != 1:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        candidates.append((summary_path.stat().st_mtime, run_id, checkpoints[0], summary))
    if not candidates:
        raise RuntimeError(f"No complete W&B run and canonical checkpoint in {run_dir}")
    _, run_id, checkpoint, summary = max(candidates, key=lambda item: item[0])
    return run_id, checkpoint, summary


def _discover_runs(noise_root: Path) -> list[tuple[float, Path, DictConfig]]:
    """Discover one seed-0 run directory per lambda from its saved Hydra config."""
    by_lambda: dict[float, tuple[Path, DictConfig]] = {}
    for config_path in sorted(noise_root.glob("lambda_*/seed_0/.hydra/config.yaml")):
        cfg = initialize_config(OmegaConf.load(config_path))
        lam = float(cfg.training.lightning.loop_closure_weight)
        by_lambda[lam] = (config_path.parents[1], cfg)

    expected = [float(value) for value in DEFAULT_LAMBDA_LOOP_VALUES]
    missing = [value for value in expected if value not in by_lambda]
    if missing:
        raise RuntimeError(f"Missing completed Hydra run directories for lambdas: {missing}")
    return [(value, *by_lambda[value]) for value in expected]


def select_sweep(
    noise_root: Path,
    *,
    n_batches: int,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate all candidates and select the best accepted lambda."""
    discovered = _discover_runs(noise_root)
    first_cfg = discovered[0][2]
    data_seed = int(first_cfg.data.flow.random_state)

    seed_everything(data_seed)
    eq, sol, dt = make_trajectories(first_cfg, save_dir=first_cfg.data.cache_dir)
    values = postprocess_data(first_cfg, sol["values"])
    seed_everything(data_seed)
    _, val_dataloader, _, trajs = create_dataloaders(
        first_cfg,
        values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )
    persistence = compute_persistence_baseline(trajs["train_trajs"].sequence)
    n_dims = int(first_cfg.model.params.input_dim)
    c2_threshold = math.sqrt(n_dims)
    c3_threshold = 0.001

    diagnostics: list[DiagnosticMetrics] = []
    candidate_records: list[dict[str, object]] = []
    for lam, run_dir, cfg in discovered:
        run_id, checkpoint_path, wandb_summary = _completed_run(run_dir)
        model_seed = data_seed + int(cfg.training.run_number)
        seed_everything(model_seed)
        model = make_model(cfg, dt, eq=eq, mu=0, sigma=1)
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval().to(device)

        # Reset before each candidate so stochastic loop construction is paired.
        seed_everything(data_seed)
        metrics = compute_all_diagnostics(
            model,
            val_dataloader,
            float(dt),
            n_batches=n_batches,
            use_loop_closure=True,
        )
        diagnostics.append(metrics)
        candidate_records.append(
            {
                "lambda_loop": lam,
                "wandb_run_id": run_id,
                "checkpoint": str(checkpoint_path),
                "checkpoint_epoch": checkpoint.get("epoch"),
                "one_step_error": metrics.one_step_error,
                "loop_closure_loss": metrics.loop_closure_loss,
                "fast_eigenvalue_fraction": metrics.fast_eigenvalue_fraction,
                "trajectory_val_loss": metrics.trajectory_val_loss,
                "c1_pass": not fails_one_step_criterion(metrics, persistence),
                "c2_pass": not fails_loop_closure_criterion(metrics, n_dims),
                "c3_pass": not fails_eigenvalue_criterion(metrics, c3_threshold),
                "wandb_recorded_trajectory_val_loss": wandb_summary.get(
                    "trajectory val_loss"
                ),
                "wandb_recorded_loop_closure_loss": wandb_summary.get(
                    "val loop closure loss"
                ),
            }
        )
        model.cpu()
        del model, checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    selection = select_best_model(
        diagnostics,
        persistence,
        n_dims,
        eigenvalue_threshold=c3_threshold,
        use_loop_closure=True,
    )
    survivors = set(selection.surviving_indices)
    for index, record in enumerate(candidate_records):
        record["accepted_after_relaxation"] = index in survivors
        record["selected"] = index == selection.best_index

    if selection.best_index is None:
        raise RuntimeError("Selection returned no best candidate")
    best = candidate_records[selection.best_index]
    return {
        "noise_root": str(noise_root),
        "observation_noise": float(first_cfg.data.postprocessing.obs_noise),
        "data_seed": data_seed,
        "run_number": int(first_cfg.training.run_number),
        "dt": float(dt),
        "dimensions": n_dims,
        "validation_batches": min(n_batches, len(val_dataloader)),
        "persistence_baseline": persistence,
        "c2_threshold_sqrt_dimensions": c2_threshold,
        "c3_fast_eigenvalue_fraction_threshold": c3_threshold,
        "criteria_applied_after_relaxation": selection.criteria_applied,
        "surviving_lambdas": [
            candidate_records[index]["lambda_loop"]
            for index in selection.surviving_indices
        ],
        "selected_lambda_loop": best["lambda_loop"],
        "selected_wandb_run_id": best["wandb_run_id"],
        "candidates": candidate_records,
        "dynamical_parameters": {
            "alpha": float(first_cfg.data.flow.alpha),
            "beta": float(first_cfg.data.flow.beta),
            "delta": float(first_cfg.data.flow.delta),
            "gamma": float(first_cfg.data.flow.gamma),
            "omega": float(first_cfg.data.flow.omega),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("noise_root", type=Path)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    result = select_sweep(args.noise_root, n_batches=args.batches, device=device)
    payload = json.dumps(result, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

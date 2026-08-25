"""Compare the completed 0% and 5% short-reset oscillator runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-forced-noise-compare-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-forced-noise-compare-cache")

import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import (
    create_heldout_test_dataloader,
    make_heldout_test_trajectories,
)
from JacobianODE.jacobians.nonautonomous import compute_augmented_jacobian_metrics
from JacobianODE.jacobians.training import make_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "training_perturbation_0.00": (
        "linear_forced_short_resets",
        REPOSITORY_ROOT / "outputs/linear_forced_oscillator/short_resets",
    ),
    "training_perturbation_0.05": (
        "linear_forced_short_resets_training_noise",
        REPOSITORY_ROOT
        / "outputs/linear_forced_oscillator/short_resets_training_noise_0.05",
    ),
}


def _checkpoint(root: Path, results: dict[str, Any]) -> Path:
    candidates = sorted(
        root.glob(
            "seed_0/artifacts/"
            f"{results['wandb']['project']}/{results['wandb']['run_id']}/"
            "checkpoints/epoch=*.ckpt"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one authoritative checkpoint under {root}")
    return candidates[0]


def _evaluate_jacobians(
    experiment_config: str,
    root: Path,
    results: dict[str, Any],
) -> tuple[dict[str, float], str]:
    cfg = initialize_config(
        load_config(overrides=[f"+experiment={experiment_config}"])
    )
    condition = cfg.evaluation.test_conditions.clean_heldout
    equation, solution, dt = make_heldout_test_trajectories(
        cfg,
        save_dir=cfg.data.cache_dir,
        heldout_config=condition,
        verbose=False,
    )
    loader, _ = create_heldout_test_dataloader(
        cfg,
        np.asarray(solution["values"]),
        heldout_config=condition,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    seed_everything(int(cfg.data.flow.random_state + cfg.training.run_number))
    model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
    checkpoint_path = _checkpoint(root, results)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    true_batches = []
    predicted_batches = []
    with torch.inference_mode():
        for batch in loader:
            true_batches.append(
                np.asarray(equation.jac(batch.numpy(), np.arange(batch.shape[1])))
            )
            predicted_batches.append(model.get_pred_jacs(batch).cpu().numpy())
    metrics = compute_augmented_jacobian_metrics(
        np.concatenate(true_batches),
        np.concatenate(predicted_batches),
        physical_state_dim=equation.physical_state_dim,
        time_index=equation.time_index,
        forcing_index=equation.forcing_jacobian_index,
    )
    return metrics, str(checkpoint_path.relative_to(REPOSITORY_ROOT))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    records: dict[str, dict[str, Any]] = {}
    for name, (experiment_config, root) in RUNS.items():
        results_path = root / "seed_0/results.json"
        results = json.loads(results_path.read_text(encoding="utf-8"))
        recomputed_jacobians, checkpoint_path = _evaluate_jacobians(
            experiment_config, root, results
        )
        saved = results["conditions"]["clean_heldout"]
        records[name] = {
            "experiment_config": experiment_config,
            "results": str(results_path.relative_to(REPOSITORY_ROOT)),
            "checkpoint": checkpoint_path,
            "wandb_run_id": results["wandb"]["run_id"],
            "jacobian": recomputed_jacobians,
            "trajectory": {
                key.removeprefix("trajectory/"): float(value)
                for key, value in saved.items()
                if key.startswith("trajectory/")
            },
            "persistence": {
                key.removeprefix("persistence/"): float(value)
                for key, value in saved.items()
                if key.startswith("persistence/")
            },
        }

    zero = records["training_perturbation_0.00"]
    five = records["training_perturbation_0.05"]
    constant_entries = {}
    for entry, truth in {
        "x_x": 0.0,
        "x_v": 1.0,
        "x_time": 0.0,
        "v_x": -1.0,
        "v_v": -0.2,
    }.items():
        constant_entries[entry] = {
            "truth": truth,
            "training_perturbation_0.00": {
                "predicted_mean": zero["jacobian"][f"{entry}_pred_mean"],
                "rmse": zero["jacobian"][f"{entry}_rmse"],
            },
            "training_perturbation_0.05": {
                "predicted_mean": five["jacobian"][f"{entry}_pred_mean"],
                "rmse": five["jacobian"][f"{entry}_rmse"],
            },
        }

    payload = {
        "schema_version": 1,
        "comparison": "5% physical-state training perturbation versus 0%",
        "condition": "clean seed-43 held-out trajectories",
        "constant_entries": constant_entries,
        "forcing_entry": {
            name: {
                metric: record["jacobian"][metric]
                for metric in (
                    "forcing_entry_rmse",
                    "forcing_entry_correlation",
                    "forcing_entry_amplitude_ratio",
                    "forcing_entry_r2",
                )
            }
            for name, record in records.items()
        },
        "aggregate_jacobian": {
            name: {
                metric: record["jacobian"][metric]
                for metric in (
                    "full_mse",
                    "full_nrmse",
                    "full_r2",
                    "physical_block_mse",
                    "physical_block_nrmse",
                    "physical_block_r2",
                    "time_column_mse",
                    "time_column_nrmse",
                    "time_column_r2",
                    "final_row_max_abs",
                )
            }
            for name, record in records.items()
        },
        "runs": records,
    }
    output_path = (
        REPOSITORY_ROOT
        / "outputs/linear_forced_oscillator/short_resets_training_noise_0.05/"
        "comparison_vs_0.00.json"
    )
    _write_json(output_path, payload)
    print(json.dumps({"output": str(output_path), **payload}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Export pointwise forced-Duffing Jacobian diagnostics for the Sites explorer."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import make_heldout_test_trajectories
from JacobianODE.jacobians.forced_duffing_diagnostics import (
    COMPONENT_INDICES,
    NOISE_LEVELS,
    RUN_NUMBERS,
    compute_component_diagnostics,
    compute_matrix_diagnostics,
    discover_final_checkpoints,
    validate_export_manifest,
)
from JacobianODE.jacobians.training import make_model


def _json_ready(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return round(number, 7) if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(payload), separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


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
            predictions.append(model.compute_jacobians(flat[start : start + batch_size]).cpu())
    return torch.cat(predictions).numpy().reshape(*values.shape[:-1], 3, 3)


def _official_metrics(results_path: Path, condition_name: str) -> dict[str, float]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    return payload["conditions"][condition_name]


def export_diagnostics(
    *,
    repository_root: Path,
    final_root: Path,
    output_root: Path,
    device: torch.device,
    batch_size: int,
    experiment_config: str = "forced_duffing_final",
) -> dict[str, Any]:
    base_cfg = initialize_config(
        load_config(overrides=[f"+experiment={experiment_config}"])
    )
    condition_names = tuple(base_cfg.evaluation.test_conditions)
    checkpoints = discover_final_checkpoints(
        final_root,
        artifact_project=str(base_cfg.wandb_project),
    )
    conditions: dict[str, dict[str, Any]] = {}
    equations: dict[str, Any] = {}
    dts: dict[str, float] = {}
    for condition_name in condition_names:
        condition_cfg = base_cfg.evaluation.test_conditions[condition_name]
        equation, solution, dt = make_heldout_test_trajectories(
            base_cfg,
            save_dir=base_cfg.data.cache_dir,
            heldout_config=condition_cfg,
            verbose=False,
        )
        values = np.asarray(solution["values"], dtype=np.float64)
        flat_values = values.reshape(-1, 3)
        truth = np.asarray(
            equation.jac(flat_values, np.arange(flat_values.shape[0])), dtype=np.float64
        ).reshape(values.shape[0], values.shape[1], 3, 3)
        phase = np.mod(float(equation.omega) * values[..., 2], 2.0 * np.pi)
        trajectories = []
        for trajectory_id in range(values.shape[0]):
            trajectories.append(
                {
                    "trajectory_id": trajectory_id,
                    "q": values[trajectory_id, :, 0],
                    "v": values[trajectory_id, :, 1],
                    "time": values[trajectory_id, :, 2],
                    "elapsed_time": values[trajectory_id, :, 2] - values[trajectory_id, 0, 2],
                    "phase": phase[trajectory_id],
                    "truth": {
                        name: truth[trajectory_id, :, row, column]
                        for name, (row, column) in COMPONENT_INDICES.items()
                    },
                }
            )
        condition_payload = {
            "schema_version": 1,
            "condition": condition_name,
            "dt": float(dt),
            "trajectory_count": int(values.shape[0]),
            "timepoint_count": int(values.shape[1]),
            "initial_phase_range": (
                list(condition_cfg.initial_phase_range)
                if condition_cfg.get("initial_phase_range") is not None
                else None
            ),
            "initial_time": float(base_cfg.data.trajectory_params.initial_time)
            if base_cfg.data.trajectory_params.get("initial_time") is not None
            else None,
            "trajectories": trajectories,
        }
        _write_json(output_root / "conditions" / f"{condition_name}.json", condition_payload)
        conditions[condition_name] = {"values": values, "truth": truth}
        equations[condition_name] = equation
        dts[condition_name] = float(dt)

    summary_models = []
    for noise in NOISE_LEVELS:
        for condition_name in condition_names:
            condition = conditions[condition_name]
            values = condition["values"]
            truth = condition["truth"]
            equation = equations[condition_name]
            chunk_models = []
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
                model = make_model(cfg, dts[condition_name], eq=equation, mu=0, sigma=1)
                checkpoint_path = checkpoints[(noise, run_number)]
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                model.to(device)
                prediction = _predict(model, values, device=device, batch_size=batch_size)
                if not np.all(np.isfinite(prediction)):
                    raise RuntimeError(
                        f"Non-finite prediction for noise={noise}, run={run_number}, "
                        f"condition={condition_name}"
                    )
                diagnostics = compute_component_diagnostics(
                    values,
                    truth,
                    prediction,
                    omega=float(equation.omega),
                    gamma=float(equation.gamma),
                )
                per_trajectory = [
                    compute_component_diagnostics(
                        values[index],
                        truth[index],
                        prediction[index],
                        omega=float(equation.omega),
                        gamma=float(equation.gamma),
                    )
                    for index in range(values.shape[0])
                ]
                results_path = final_root / f"noise_{noise}" / f"seed_{run_number}" / "results.json"
                model_payload = {
                    "run_number": run_number,
                    "model_initialization_seed": int(cfg.data.flow.random_state + run_number),
                    "checkpoint": _relative(checkpoint_path, repository_root),
                    "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
                    "checkpoint_global_step": int(checkpoint.get("global_step", -1)),
                    "diagnostics": diagnostics,
                    "per_trajectory_diagnostics": per_trajectory,
                    "matrix_diagnostics": compute_matrix_diagnostics(truth, prediction),
                    "official_metrics": _official_metrics(results_path, condition_name),
                    "predictions": [
                        {
                            "trajectory_id": trajectory_id,
                            **{
                                name: prediction[trajectory_id, :, row, column]
                                for name, (row, column) in COMPONENT_INDICES.items()
                            },
                        }
                        for trajectory_id in range(values.shape[0])
                    ],
                }
                chunk_models.append(model_payload)
                summary_models.append(
                    {
                        "noise": noise,
                        "condition": condition_name,
                        **{key: value for key, value in model_payload.items() if key != "predictions"},
                    }
                )
                del model, checkpoint, prediction
            _write_json(
                output_root / "predictions" / f"noise_{noise}" / f"{condition_name}.json",
                {
                    "schema_version": 1,
                    "noise": noise,
                    "condition": condition_name,
                    "models": chunk_models,
                },
            )

    manifest = {
        "schema_version": 1,
        "title": "Forced-Duffing Jacobian Failure Explorer",
        "noise_levels": list(NOISE_LEVELS),
        "run_numbers": list(RUN_NUMBERS),
        "conditions": list(condition_names),
        "model_count": len(NOISE_LEVELS) * len(RUN_NUMBERS),
        "trajectory_count_per_condition": 8,
        "timepoint_count_per_trajectory": 1200,
        "heldout_seed": 43,
        "development_seed": 42,
        "duffing_parameters": {
            name: float(base_cfg.data.flow[name])
            for name in ("alpha", "beta", "delta", "gamma", "omega")
        },
        "component_indices": COMPONENT_INDICES,
        "checkpoint_selection": "mean validation loss",
        "experiment_config": experiment_config,
        "wandb_project": str(base_cfg.wandb_project),
        "selected_lambdas": {
            key: float(value)
            for key, value in base_cfg.evaluation.selected_lambda_provenance.get(
                "selected_lambdas", {}
            ).items()
        },
        "dataset_recipe": {
            "development_split": {"train": 26, "validation": 6},
            "heldout_trajectories": 8,
            "initial_state_distribution": str(
                base_cfg.data.trajectory_params.get(
                    "initial_state_distribution", "uniform"
                )
            ),
            "initial_state_sd": list(
                base_cfg.data.trajectory_params.get("initial_state_sd", [])
            ),
            "initial_time": base_cfg.data.trajectory_params.get("initial_time"),
            "noise_scale_indices": list(
                base_cfg.data.postprocessing.get("noise_scale_indices", [])
            ),
            "noise_apply_indices": list(
                base_cfg.data.postprocessing.get("noise_apply_indices", [])
            ),
            "normalization": bool(base_cfg.data.postprocessing.normalize),
        },
        "sampling_note": (
            "Pointwise diagnostics use every clean held-out trajectory point; official metrics "
            "retain the repository evaluation-window sampling and are displayed separately."
        ),
        "phase_caveat": (
            "Every clean held-out trajectory starts at t0 = 0 and traverses all forcing "
            "phases over 12 periods. There is no special initial-phase test condition."
            if condition_names == ("clean_heldout",)
            else "Both conditions traverse all forcing phases over 12 periods; only their "
            "initial phase ranges differ."
        ),
    }
    validate_export_manifest(manifest, condition_names=condition_names)
    _write_json(output_root / "manifest.json", manifest)
    _write_json(output_root / "summary.json", {"schema_version": 1, "models": summary_models})
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/nonautonomous_duffing/final")
    )
    parser.add_argument(
        "--experiment-config",
        default="forced_duffing_final",
        help="Hydra experiment config name without the .yaml suffix",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    repository_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-forced-duffing-export-mpl")
    manifest = export_diagnostics(
        repository_root=repository_root,
        final_root=args.root,
        output_root=args.output,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        experiment_config=args.experiment_config,
    )
    print(json.dumps({"output": str(args.output), **manifest}, indent=2))


if __name__ == "__main__":
    main()

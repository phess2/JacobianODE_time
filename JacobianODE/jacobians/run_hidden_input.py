"""Hydra entry point for the trial-varying exogenous-input experiment."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from .core import seed_everything
from .hidden_input.data import generate_hidden_input_dataset
from .hidden_input.evaluation import evaluate_test_condition
from .hidden_input.models import AdditiveInputJacobian, AutonomousJacobian
from .hidden_input.training import alternating_train

log = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n")


def _make_model(cfg: DictConfig, device: torch.device) -> torch.nn.Module:
    hidden_dims = [int(value) for value in cfg.model.hidden_dims]
    common = {"hidden_dims": hidden_dims, "activation": str(cfg.model.activation)}
    if cfg.condition == "autonomous":
        return AutonomousJacobian(**common).to(device)
    if cfg.condition == "oracle":
        mode = "oracle"
        initial_g = list(cfg.model.oracle_initial_g)
    elif cfg.condition == "hidden_known_direction":
        mode = "known"
        initial_g = [0.0, 1.0]
    elif cfg.condition == "hidden_unknown_direction":
        mode = "learned_normalized"
        generator = torch.Generator().manual_seed(int(cfg.model_seed) + 91)
        initial_g = torch.randn(2, generator=generator).tolist()
    else:
        raise ValueError(f"Unknown condition: {cfg.condition}")
    return AdditiveInputJacobian(
        input_direction=mode,
        initial_g=initial_g,
        epsilon=float(cfg.model.direction_epsilon),
        **common,
    ).to(device)


def _setup_wandb(cfg: DictConfig, resolved: dict[str, Any]):
    if not bool(cfg.wandb.enabled):
        return None
    import wandb

    return wandb.init(
        entity=None if cfg.wandb.entity is None else str(cfg.wandb.entity),
        project=str(cfg.wandb.project),
        group=str(cfg.wandb.group),
        name=str(cfg.wandb.name),
        mode=str(cfg.wandb.mode),
        config=resolved,
        tags=["hidden-input", "rectangular-jacobian", str(cfg.condition)],
    )


@hydra.main(version_base="1.3", config_path="conf/hidden_input", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.model_seed))
    output_dir = Path.cwd()
    original_dir = Path(hydra.utils.get_original_cwd())
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    _write_json(output_dir / "resolved_config.json", resolved)

    data_config = dict(resolved["data"])
    dataset = generate_hidden_input_dataset(
        data_config,
        original_dir / str(cfg.data.cache_root),
    )
    device_name = str(cfg.device)
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    dtype = torch.float32
    times = torch.as_tensor(dataset.observed.times, dtype=dtype, device=device)
    frequencies = torch.as_tensor(cfg.data.frequencies, dtype=dtype, device=device)
    observed = {
        name: torch.as_tensor(values, dtype=dtype, device=device)
        for name, values in dataset.observed.states.items()
    }
    trajectory_limit = cfg.training.get("trajectory_limit")
    if trajectory_limit is not None:
        limit = int(trajectory_limit)
        if limit <= 0:
            raise ValueError("training.trajectory_limit must be positive")
        observed = {name: values[:limit] for name, values in observed.items()}
    model = _make_model(cfg, device)
    wandb_run = _setup_wandb(cfg, resolved)

    def log_callback(values: dict[str, float], step: int) -> None:
        if wandb_run is not None:
            wandb_run.log(values, step=step)

    oracle_train = oracle_validation = None
    if cfg.condition == "oracle":
        oracle_train = torch.as_tensor(
            dataset.sealed.coefficients["train"][: observed["train"].shape[0]],
            dtype=dtype,
            device=device,
        )
        oracle_validation = torch.as_tensor(
            dataset.sealed.coefficients["val"][: observed["val"].shape[0]],
            dtype=dtype,
            device=device,
        )
    training_config = dict(resolved["training"])
    training_result = alternating_train(
        model,
        observed["train"],
        observed["val"],
        times,
        frequencies,
        training_config,
        condition=str(cfg.condition),
        model_seed=int(cfg.model_seed),
        oracle_train_coefficients=oracle_train,
        oracle_validation_coefficients=oracle_validation,
        log_callback=log_callback,
    )
    checkpoint_path = output_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": training_result.model_state,
            "condition": str(cfg.condition),
            "model_seed": int(cfg.model_seed),
            "best_round": training_result.best_round,
            "best_validation_loss": training_result.best_validation_loss,
            "config": resolved,
        },
        checkpoint_path,
    )
    with (output_dir / "training_history.csv").open("w", newline="") as file:
        keys = sorted({key for row in training_result.history for key in row})
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(training_result.history)
    _write_json(output_dir / "training_history.json", training_result.history)

    evaluation = evaluate_test_condition(
        model,
        observed["test"],
        torch.as_tensor(
            dataset.sealed.clean_states["test"][: observed["test"].shape[0]],
            dtype=dtype,
            device=device,
        ),
        dataset.sealed.inputs["test"][: observed["test"].shape[0]],
        torch.as_tensor(
            dataset.sealed.coefficients["test"][: observed["test"].shape[0]],
            dtype=dtype,
            device=device,
        ),
        times,
        frequencies,
        training_config,
        condition=str(cfg.condition),
        model_seed=int(cfg.model_seed),
    )
    np.savez_compressed(output_dir / "evaluation_arrays.npz", **evaluation.arrays)
    if evaluation.inferred_coefficients is not None:
        np.save(output_dir / "test_inferred_coefficients.npy", evaluation.inferred_coefficients)
    if evaluation.half_inferred_coefficients is not None:
        np.save(
            output_dir / "test_half_inferred_coefficients.npy",
            evaluation.half_inferred_coefficients,
        )

    hydra_runtime = HydraConfig.get().runtime
    result = {
        "condition": str(cfg.condition),
        "model_seed": int(cfg.model_seed),
        "data_seed": int(cfg.data.data_seed),
        "nominal_observation_noise": float(dataset.observed.nominal_noise),
        "scaled_observation_noise": float(dataset.observed.scaled_noise),
        "dataset_cache": str(dataset.cache_dir),
        "best_round": training_result.best_round,
        "best_validation_loss": training_result.best_validation_loss,
        "metrics": evaluation.metrics,
        "wandb": {
            "project": str(cfg.wandb.project),
            "group": str(cfg.wandb.group),
            "run_id": None if wandb_run is None else wandb_run.id,
            "run_url": None if wandb_run is None else wandb_run.url,
        },
        "hydra": {
            "output_dir": str(output_dir),
            "config_sources": [source.path for source in hydra_runtime.config_sources],
        },
        "artifacts": {
            "checkpoint": str(checkpoint_path),
            "training_history": str(output_dir / "training_history.csv"),
            "evaluation_arrays": str(output_dir / "evaluation_arrays.npz"),
        },
    }
    _write_json(output_dir / "results.json", result)
    _write_json(
        output_dir / "manifest.json",
        {
            "dataset": dataset.manifest,
            "run": resolved,
            "leakage_contract": {
                "hidden_training_received_true_u": False
                if str(cfg.condition).startswith("hidden")
                else None,
                "validation_selection_used_true_u": False
                if str(cfg.condition).startswith("hidden")
                else None,
                "test_metrics_used_for_selection": False,
                "numerical_state_derivatives_used": False,
                "predicted_u_derivative": False,
            },
        },
    )
    if wandb_run is not None:
        wandb_run.log({f"test/{key}": value for key, value in evaluation.metrics.items() if isinstance(value, (int, float))})
        wandb_run.summary["best_round"] = training_result.best_round
        wandb_run.summary["best_validation_loss"] = training_result.best_validation_loss
        wandb_run.finish()
    log.info("Completed %s seed %s in %s", cfg.condition, cfg.model_seed, output_dir)


if __name__ == "__main__":
    main()

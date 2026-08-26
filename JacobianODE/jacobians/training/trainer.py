"""Training utilities for JacobianODE."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import lightning as L
import numpy as np
import torch
import wandb
from hydra.utils import instantiate
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from ..core.types import in_ipython
from ..lightning_base import PercentEarlyStopping
from ..nonautonomous import (
    save_jacobian_entry_comparison,
    save_time_jacobian_diagnostic,
)

logger = logging.getLogger(__name__)


class TrainingExposure(Callback):
    """Count the batches and windows actually processed during fitting."""

    def __init__(self) -> None:
        super().__init__()
        self.batches_seen = 0
        self.examples_seen = 0
        self.epochs_completed = 0

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del trainer, pl_module, outputs, batch_idx
        self.batches_seen += 1
        self.examples_seen += int(batch.shape[0])

    def on_train_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> None:
        del trainer, pl_module
        self.epochs_completed += 1


def train_model(
    cfg: DictConfig,
    lit_model: L.LightningModule,
    train_dataloaders: Union[DataLoader, List[DataLoader]],
    val_dataloaders: Union[DataLoader, List[DataLoader]],
    name: str,
    project: str,
    entity: Optional[str] = None,
    test_dataloaders: Optional[Union[DataLoader, List[DataLoader]]] = None,
    test_condition_names: Optional[Sequence[str]] = None,
    diagnostic_images: Optional[Dict[str, str]] = None,
    jacobian_diagnostic_values: Optional[Dict[str, np.ndarray]] = None,
    jacobian_diagnostic_dir: Optional[str] = None,
    verification_output: Optional[str] = None,
    results_output: Optional[str] = None,
) -> Optional[List[Dict[str, float]]]:
    """Train the model using PyTorch Lightning.

    Sets up the training environment including callbacks, logging, and training
    parameters, then executes the training process.

    Args:
        cfg: Configuration object containing training parameters.
        lit_model: The PyTorch Lightning model to train.
        train_dataloaders: Training data loader(s).
        val_dataloaders: Validation data loader(s).
        name: Name of the training run.
        project: W&B project name.
        entity: W&B entity/team name. Defaults to None.
        test_dataloaders: Optional independent held-out loader evaluated with the
            best validation checkpoint after fitting.
        test_condition_names: Stable names for multiple held-out loaders.
        diagnostic_images: Optional mapping of W&B image names to local paths.
        jacobian_diagnostic_values: Clean full held-out trajectories for post-fit
            time-column Jacobian plots, keyed by condition name.
        jacobian_diagnostic_dir: Directory for post-fit Jacobian plots.
        verification_output: Optional JSON path for held-out acceptance results.
        results_output: Optional JSON path for raw named held-out results.

    Example:
        >>> train_model(cfg, lit_model, train_dl, val_dl, name="run1", project="my-project")
        >>> # Training complete, model checkpoints saved

    Note:
        This function will call wandb.finish() after training completes.
        The training strategy is automatically set to 'ddp_notebook' if running
        in a Jupyter environment.
    """
    # Set up logger
    logger_kwargs = {
        "name": name,
        "project": project,
    }
    if entity is not None:
        logger_kwargs["entity"] = entity

    experiment_logger = instantiate(cfg.training.logger, **logger_kwargs)

    # Only update the logger config in the main process (rank 0)
    if os.getenv("LOCAL_RANK") == "0" or os.getenv("LOCAL_RANK") is None:
        experiment_logger.experiment.config.update(
            OmegaConf.to_container(cfg, resolve=True)
        )
        for image_name, image_path in (diagnostic_images or {}).items():
            experiment_logger.experiment.log(
                {image_name: wandb.Image(image_path)}, commit=False
            )

    # Set up callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor=cfg.training.model_checkpoint.monitor,
        save_top_k=cfg.training.model_checkpoint.save_top_k,
        mode=cfg.training.model_checkpoint.mode,
    )

    trajectory_checkpoint_cfg = cfg.training.get("trajectory_model_checkpoint")
    if trajectory_checkpoint_cfg is None:
        traj_checkpoint = ModelCheckpoint(
            monitor="trajectory val_loss",
            save_top_k=1,
            mode="min",
            filename="traj-best-{epoch:02d}-{trajectory val_loss:.4f}",
        )
    else:
        traj_checkpoint = ModelCheckpoint(
            monitor=trajectory_checkpoint_cfg.monitor,
            save_top_k=trajectory_checkpoint_cfg.save_top_k,
            mode=trajectory_checkpoint_cfg.mode,
            filename=trajectory_checkpoint_cfg.filename,
        )

    early_stopping_callback = None
    if cfg.training.early_stopping.get("enabled", True):
        if cfg.training.early_stopping.early_stopping_mode == "percent_thresh":
            early_stopping_callback = PercentEarlyStopping(
                monitor=cfg.training.early_stopping.monitor,
                patience=cfg.training.early_stopping.early_stopping_patience,
                mode=cfg.training.early_stopping.mode,
                percent_thresh=cfg.training.early_stopping.percent_thresh,
            )
        else:
            early_stopping_callback = EarlyStopping(
                monitor=cfg.training.early_stopping.monitor,
                patience=cfg.training.early_stopping.early_stopping_patience,
                mode=cfg.training.early_stopping.mode,
            )

    training_exposure = TrainingExposure()

    # Check if interactive environment
    if in_ipython():
        strategy = "ddp_notebook"
    elif test_dataloaders is not None:
        # A one-device DDP script launcher terminates after ``fit`` and never
        # reaches the optional held-out phase below. The smoke evaluation is a
        # single-GPU workflow, so keep it in the current process.
        strategy = "auto"
    else:
        strategy = "ddp"

    # Extract gradient clipping parameters from the lightning model
    gradient_clip_val = lit_model.gradient_clip_val
    gradient_clip_algorithm = lit_model.gradient_clip_algorithm

    # Create trainer
    callbacks = [checkpoint_callback, traj_checkpoint, training_exposure]
    if early_stopping_callback is not None:
        callbacks.append(early_stopping_callback)

    trainer = L.Trainer(
        callbacks=callbacks,
        logger=experiment_logger,
        log_every_n_steps=10,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm=gradient_clip_algorithm,
        **cfg.training.trainer_params,
        devices="auto",
        strategy=strategy,
    )

    logger.info(f"Starting training run: {name}")
    trainer.fit(
        model=lit_model,
        train_dataloaders=train_dataloaders,
        val_dataloaders=val_dataloaders,
    )

    if isinstance(train_dataloaders, list):
        available_windows = sum(len(loader.dataset) for loader in train_dataloaders)
        available_batches = sum(len(loader) for loader in train_dataloaders)
    else:
        available_windows = len(train_dataloaders.dataset)
        available_batches = len(train_dataloaders)
    exposure_summary = {
        "available_training_windows": int(available_windows),
        "available_training_batches": int(available_batches),
        "batches_seen": int(training_exposure.batches_seen),
        "examples_seen": int(training_exposure.examples_seen),
        "optimizer_steps": int(trainer.global_step),
        "epochs_completed": int(training_exposure.epochs_completed),
        "batch_size": int(cfg.training.batch_size),
        "accumulate_grad_batches": int(
            cfg.training.trainer_params.accumulate_grad_batches
        ),
        "limit_train_batches": float(
            cfg.training.trainer_params.limit_train_batches
        ),
    }
    training_sampling_cfg = cfg.data.get("training_sampling")
    if training_sampling_cfg is not None and training_sampling_cfg.get(
        "enabled", False
    ):
        trajectory_cfg = training_sampling_cfg.trajectory_params
        exposure_summary.update(
            {
                "training_trajectories": int(trajectory_cfg.num_ics),
                "points_per_trajectory": int(trajectory_cfg.pts_per_period)
                * int(trajectory_cfg.n_periods),
                "raw_training_points": int(trajectory_cfg.num_ics)
                * int(trajectory_cfg.pts_per_period)
                * int(trajectory_cfg.n_periods),
            }
        )
    experiment_logger.experiment.summary.update(
        {f"training_exposure/{key}": value for key, value in exposure_summary.items()}
    )

    test_results = None
    if test_dataloaders is not None:
        # Loading the selected weights explicitly keeps held-out evaluation in
        # the current Submitit worker.  Lightning's second-stage checkpoint
        # connector can hand control back to Submitit immediately after a fit
        # on this site's SLURM environment, before the test loop is entered.
        checkpoint = torch.load(
            checkpoint_callback.best_model_path,
            map_location=lit_model.device,
            weights_only=False,
        )
        lit_model.load_state_dict(checkpoint["state_dict"])
        lit_model.test_condition_names = (
            list(test_condition_names) if test_condition_names is not None else None
        )
        generated_diagnostics = {}
        is_rank_zero = os.getenv("LOCAL_RANK") in (None, "0")
        if is_rank_zero and jacobian_diagnostic_values:
            if jacobian_diagnostic_dir is None:
                raise ValueError(
                    "jacobian_diagnostic_dir is required with diagnostic values"
                )
            model_dtype = next(lit_model.parameters()).dtype
            for condition_name, values in jacobian_diagnostic_values.items():
                state_batch = torch.as_tensor(
                    values,
                    dtype=model_dtype,
                    device=lit_model.device,
                )
                with torch.no_grad():
                    predicted = lit_model.get_pred_jacs(state_batch).cpu().numpy()
                true = lit_model.eq.jac(values, np.arange(values.shape[1]))
                if hasattr(lit_model.eq, "time_index"):
                    diagnostic_kind = "time_jacobian"
                    if not np.all(
                        predicted[..., lit_model.eq.time_index, :] == 0.0
                    ):
                        raise RuntimeError(
                            "Structured model produced a nonzero final row"
                        )
                    plot_path = save_time_jacobian_diagnostic(
                        values,
                        true,
                        predicted,
                        Path(jacobian_diagnostic_dir)
                        / f"{condition_name}_time_jacobian.png",
                        omega=float(lit_model.eq.omega),
                    )
                elif hasattr(lit_model.eq, "forcing_input_index"):
                    diagnostic_kind = "explicit_forcing_jacobian"
                    fixed_rows = list(lit_model.eq.fixed_jacobian_row_indices)
                    if not np.allclose(
                        predicted[..., fixed_rows, :],
                        true[..., fixed_rows, :],
                        rtol=1e-6,
                        atol=1e-7,
                    ):
                        raise RuntimeError(
                            "Structured model changed the known forcing-generator rows"
                        )
                    state_labels = getattr(
                        lit_model.eq, "state_labels", ("x", "v", "u", "q")
                    )
                    title = (
                        "Linear oscillator with known periodic phase"
                        if tuple(state_labels) == ("x", "v", "c", "s")
                        else "Linear oscillator with explicit known forcing"
                    )
                    plot_path = save_jacobian_entry_comparison(
                        values,
                        true,
                        predicted,
                        Path(jacobian_diagnostic_dir)
                        / f"{condition_name}_explicit_forcing_jacobian.png",
                        title=title,
                        state_labels=state_labels,
                        horizontal_values=np.arange(values.shape[1])
                        * float(lit_model.dt),
                        horizontal_label="elapsed sampled time",
                    )
                else:
                    continue
                generated_diagnostics[condition_name] = str(plot_path)
                experiment_logger.experiment.log(
                    {
                        f"evaluation/{condition_name}_{diagnostic_kind}": wandb.Image(
                            str(plot_path)
                        )
                    },
                    commit=False,
                )
        test_results = trainer.test(
            model=lit_model,
            dataloaders=test_dataloaders,
            ckpt_path=None,
        )
        if test_results:
            if test_condition_names is None:
                verification = compute_verification_summary(test_results[0])
            else:
                verification = None
            if is_rank_zero and verification is not None:
                experiment_logger.experiment.summary.update(verification)
                if verification_output is not None:
                    output_path = Path(verification_output)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_text(
                        json.dumps(
                            {"metrics": test_results[0], "verification": verification},
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
            if is_rank_zero and results_output is not None:
                payload = build_test_result_payload(
                    cfg,
                    test_results,
                    test_condition_names or (),
                    wandb_run_id=experiment_logger.experiment.id,
                    wandb_run_name=experiment_logger.experiment.name,
                    diagnostic_paths=generated_diagnostics,
                    training_exposure=exposure_summary,
                )
                output_path = Path(results_output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
                temporary_path.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                temporary_path.replace(output_path)
                experiment_logger.experiment.summary.update(
                    {"evaluation/results_output": str(output_path)}
                )

    wandb.finish()
    logger.info(f"Training complete for run: {name}")
    return test_results


def build_test_result_payload(
    cfg: DictConfig,
    test_results: Sequence[Dict[str, float]],
    condition_names: Sequence[str],
    *,
    wandb_run_id: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    diagnostic_paths: Optional[Dict[str, str]] = None,
    training_exposure: Optional[Dict[str, Union[int, float]]] = None,
) -> Dict[str, Any]:
    """Build the per-model, non-aggregated final-evaluation record."""
    if len(test_results) != len(condition_names):
        raise ValueError("Each test result must have exactly one condition name")

    conditions: Dict[str, Dict[str, float]] = {}
    for condition_name, metrics in zip(condition_names, test_results):
        prefix = f"test/{condition_name}/"
        if not metrics or not all(key.startswith(prefix) for key in metrics):
            raise ValueError(f"Unexpected metric namespace for {condition_name}")
        conditions[condition_name] = {
            key.removeprefix(prefix): float(value) for key, value in metrics.items()
        }

    flow_parameters = {
        name: float(cfg.data.flow[name])
        for name in (
            "alpha",
            "beta",
            "delta",
            "gamma",
            "k",
            "c",
            "amplitude",
            "omega",
            "dt",
        )
        if name in cfg.data.flow
    }
    phase_split = cfg.evaluation.get("forcing_phase_split")
    experiment = {
        "observation_noise": float(cfg.data.postprocessing.obs_noise),
        "lambda_loop": float(cfg.training.lightning.loop_closure_weight),
        "development_data_seed": int(cfg.data.flow.random_state),
        "run_number": int(cfg.training.run_number),
        "model_initialization_seed": int(
            cfg.data.flow.random_state + cfg.training.run_number
        ),
        "system_target": cfg.data.flow._target_,
        "system_parameters": flow_parameters,
        "process_noise": float(cfg.data.trajectory_params.noise),
        "forcing_phase_split": (
            OmegaConf.to_container(phase_split, resolve=True)
            if phase_split is not None
            else None
        ),
    }
    if "harmonic_count" in cfg.data.flow:
        experiment["fourier_forcing"] = {
            name: OmegaConf.to_container(cfg.data.flow[name], resolve=True)
            if OmegaConf.is_config(cfg.data.flow[name])
            else cfg.data.flow[name]
            for name in (
                "harmonic_count",
                "cosine_coefficients",
                "sine_coefficients",
                "forcing_seed",
                "coefficient_scale",
                "target_rms",
                "reference_amplitude",
                "omega",
            )
        }
    training_sampling = cfg.data.get("training_sampling")
    if training_sampling is not None and training_sampling.get("enabled", False):
        experiment["training_sampling"] = OmegaConf.to_container(
            training_sampling,
            resolve=True,
        )
    if cfg.get("data_scale_multiplier") is not None:
        experiment["data_scale_multiplier"] = int(cfg.data_scale_multiplier)
    perturbation_fraction = cfg.training.lightning.get(
        "training_perturbation_fraction"
    )
    if perturbation_fraction is not None:
        experiment["training_perturbation"] = {
            "fraction": float(perturbation_fraction),
            "absolute_scale": float(cfg.training.lightning.obs_noise_scale),
            "scale_indices": list(cfg.data.postprocessing.noise_scale_indices),
            "apply_indices": list(range(int(cfg.data.augmentation.physical_state_dim))),
            "time_index": int(cfg.data.augmentation.time_index),
            "applied_to_loop_closure": False,
        }
    if cfg.data.flow._target_.endswith("ForcedDuffing"):
        experiment["duffing_parameters"] = flow_parameters

    payload = {
        "schema_version": 1,
        "wandb": {
            "entity": cfg.get("wandb_entity"),
            "project": cfg.get("wandb_project"),
            "group": cfg.training.logger.get("group"),
            "run_id": wandb_run_id,
            "run_name": wandb_run_name,
        },
        "experiment": experiment,
        "conditions": conditions,
        "diagnostic_paths": dict(diagnostic_paths or {}),
    }
    if training_exposure is not None:
        payload["training_exposure"] = dict(training_exposure)
    return payload


def compute_verification_summary(metrics: Dict[str, float]) -> Dict[str, Union[bool, float]]:
    """Evaluate the forced-Duffing smoke-test stopping criteria."""
    checks = {
        "verification/full_trajectory_beats_persistence": (
            metrics["test/trajectory/one_step_mse"]
            < metrics["test/persistence/full_mse"]
        ),
        "verification/physical_trajectory_beats_persistence": (
            metrics["test/trajectory/physical_one_step_mse"]
            < metrics["test/persistence/physical_mse"]
        ),
        "verification/full_jacobian_recovered": (
            metrics["test/jacobian/full_nrmse"] < 1.0
        ),
        "verification/physical_block_recovered": (
            metrics["test/jacobian/physical_block_nrmse"] < 1.0
        ),
        "verification/forcing_entry_recovered": (
            metrics["test/jacobian/forcing_entry_nrmse"] < 1.0
            and metrics["test/jacobian/forcing_entry_correlation"] > 0.0
            and metrics["test/jacobian/forcing_entry_amplitude_ratio"] > 0.1
        ),
        "verification/final_row_approximately_zero": (
            metrics["test/jacobian/final_row_relative_rms"] <= 0.1
        ),
    }
    checks["verification/all_pass"] = all(checks.values())
    return checks

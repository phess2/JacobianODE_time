"""Main training script for JacobianODE.

This script provides the entry point for training Jacobian-based ODE models
using Hydra for configuration management.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

# Import from new modular structure
from .core import in_ipython, initialize_config, seed_everything
from .data import (
    create_dataloaders,
    create_heldout_test_dataloader,
    create_training_sampling_dataloaders,
    make_heldout_test_trajectories,
    make_training_sampling_trajectories,
    make_trajectories,
    normalize_data,
    postprocess_data,
)
from .nonautonomous import (
    save_forced_duffing_diagnostic,
    validate_forcing_phase_split,
)
from .training import make_model, train_model, log_training_info, setup_wandb

# Set up logging
log = logging.getLogger("JacobianLogger")


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def train_jacobians(cfg: DictConfig) -> None:
    """Train a JacobianODE model.

    This function orchestrates the complete training pipeline:
    1. Initial setup (GPU, logging, config)
    2. Data generation and preprocessing
    3. DataLoader creation
    4. W&B setup
    5. Model creation
    6. Training

    Args:
        cfg: Hydra configuration object containing all training parameters.
    """
    # ----------------------------------------
    # INITIAL SETUP
    # ----------------------------------------
    log.info("Starting JacobianODE training")

    torch.set_float32_matmul_precision("high")
    num_gpus = torch.cuda.device_count()

    log.info(f"Number of available GPUs: {num_gpus}")
    log.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Initialize configuration (non-mutating)
    cfg = initialize_config(cfg)

    # ----------------------------------------
    # GENERATE DATA
    # ----------------------------------------
    # Set seeds for reproducibility
    # Keep trajectories, observation noise, and the development split identical
    # across the five network initializations. ``run_number`` is applied only to
    # model initialization below.
    seed_everything(cfg.data.flow.random_state)

    eq, sol, dt = make_trajectories(cfg, save_dir=cfg.data.cache_dir)
    values_raw = sol["values"]
    training_sampling = cfg.data.get("training_sampling")
    training_values_raw = None
    if training_sampling is not None and training_sampling.get("enabled", False):
        _, training_sol, training_dt = make_training_sampling_trajectories(
            cfg,
            save_dir=cfg.data.cache_dir,
        )
        if not np.isclose(float(training_dt), float(dt)):
            raise ValueError(
                "Training-only and reference trajectory dt values must match"
            )
        training_values_raw = training_sol["values"]

    # Select which solution to use for noise scaling
    raw_values_noise = None
    if (
        cfg.data.data_type == "wmtask"
        and cfg.data.trajectory_params.model_to_load != "final"
    ):
        temp_cfg = cfg.copy()
        temp_cfg.data.trajectory_params.model_to_load = "final"
        _, sol_noise, _ = make_trajectories(temp_cfg, save_dir=cfg.data.cache_dir)
        raw_values_noise = sol_noise["values"]

    # ----------------------------------------
    # POSTPROCESS DATA
    # ----------------------------------------
    values = postprocess_data(
        cfg,
        values_raw,
        raw_values_to_use_for_noise=raw_values_noise,
        scale_training_perturbation=training_values_raw is None,
    )
    training_values = None
    if training_values_raw is not None:
        if cfg.data.postprocessing.normalize:
            raise ValueError(
                "Training-only trajectory sampling currently requires normalize=false"
            )
        training_values = postprocess_data(
            cfg,
            training_values_raw,
            raw_values_to_use_for_noise=raw_values_noise,
        )

    if cfg.data.postprocessing.normalize:
        values, mu, sigma = normalize_data(values)
    else:
        mu = 0
        sigma = 1

    # ----------------------------------------
    # CREATE DATALOADERS
    # ----------------------------------------
    # Re-seed here so the split is independent of whether trajectories came from
    # cache or were freshly integrated.
    seed_everything(cfg.data.flow.random_state)
    if training_values is None:
        train_dataloader, val_dataloader, test_dataloader, trajs = create_dataloaders(
            cfg, values
        )
    else:
        train_dataloader, val_dataloader, test_dataloader, trajs = (
            create_training_sampling_dataloaders(cfg, training_values, values)
        )

    heldout_dataloader = None
    test_condition_names = None
    diagnostic_images = None
    jacobian_diagnostic_values = None
    jacobian_diagnostic_dir = None
    verification_output = None
    results_output = None
    evaluation_cfg = cfg.get("evaluation")
    if evaluation_cfg is not None and evaluation_cfg.get("run_heldout_after_fit", False):
        test_conditions = evaluation_cfg.get("test_conditions")
        if test_conditions:
            if evaluation_cfg.get("forcing_phase_split") is not None:
                validate_forcing_phase_split(evaluation_cfg.forcing_phase_split)
            heldout_dataloaders = []
            test_condition_names = list(test_conditions.keys())
            diagnostic_images = {}
            jacobian_diagnostic_values = {}
            diagnostic_dir = Path(evaluation_cfg.diagnostic_dir)
            jacobian_diagnostic_dir = str(diagnostic_dir)
            for condition_name in test_condition_names:
                condition_cfg = test_conditions[condition_name]
                _, heldout_sol, heldout_dt = make_heldout_test_trajectories(
                    cfg,
                    save_dir=cfg.data.cache_dir,
                    verbose=True,
                    heldout_config=condition_cfg,
                )
                if not np.isclose(float(heldout_dt), float(dt)):
                    raise ValueError(
                        "Development and held-out trajectory dt values must match"
                    )
                heldout_values = heldout_sol["values"]
                jacobian_diagnostic_values[condition_name] = heldout_values.copy()
                if cfg.data.postprocessing.normalize:
                    heldout_values = (heldout_values - mu) / sigma
                dataloader, _ = create_heldout_test_dataloader(
                    cfg,
                    heldout_values,
                    heldout_config=condition_cfg,
                )
                heldout_dataloaders.append(dataloader)
                diagnostic_path = save_forced_duffing_diagnostic(
                    heldout_sol["values"],
                    eq,
                    diagnostic_dir / f"{condition_name}.png",
                )
                diagnostic_images[f"data/{condition_name}_trajectories"] = str(
                    diagnostic_path
                )
            heldout_dataloader = heldout_dataloaders
            results_output = evaluation_cfg.get("results_output")
        else:
            _, heldout_sol, heldout_dt = make_heldout_test_trajectories(
                cfg,
                save_dir=cfg.data.cache_dir,
                verbose=True,
            )
            if not np.isclose(float(heldout_dt), float(dt)):
                raise ValueError("Development and held-out trajectory dt values must match")
            heldout_values = heldout_sol["values"]
            if cfg.data.postprocessing.normalize:
                heldout_values = (heldout_values - mu) / sigma
            heldout_dataloader, _ = create_heldout_test_dataloader(cfg, heldout_values)
            diagnostic_path = save_forced_duffing_diagnostic(
                heldout_sol["values"],
                eq,
                evaluation_cfg.diagnostic_plot,
            )
            diagnostic_images = {
                "data/forced_duffing_trajectories": str(diagnostic_path)
            }
            verification_output = evaluation_cfg.get("verification_report")

    if evaluation_cfg is not None:
        OmegaConf.update(
            cfg,
            "evaluation.model_initialization_seed",
            int(cfg.data.flow.random_state + cfg.training.run_number),
            force_add=True,
        )
        if hasattr(eq, "period"):
            OmegaConf.update(
                cfg,
                "evaluation.forcing_period",
                float(eq.period),
                force_add=True,
            )

    # ----------------------------------------
    # SET UP WANDB
    # ----------------------------------------
    prompt_entity = cfg.wandb_entity is None and os.environ.get("WANDB_ENTITY") is None
    name, project, entity = setup_wandb(
        cfg,
        trajs,
        raw_values_to_use_for_noise=raw_values_noise,
        prompt_entity=prompt_entity,
    )

    # ----------------------------------------
    # MAKE MODEL
    # ----------------------------------------
    if "NeuralODE" in cfg.model.params._target_:
        cfg.model.params.dt = float(dt)

    if cfg.training.lightning.use_base_deriv_pt:
        x0 = trajs["train_trajs"].sequence.mean(dim=(0, 1))
    else:
        x0 = None

    # Re-seed with run_number offset for model initialization
    seed_everything(cfg.data.flow.random_state + cfg.training.run_number)

    if cfg.data.train_test_params.delay_embedding_params.n_delays > 1:
        lit_model = make_model(cfg, dt, eq=None, project=project, mu=mu, sigma=sigma, verbose=True)
    else:
        lit_model = make_model(cfg, dt, eq=eq, project=project, x0=x0, mu=mu, sigma=sigma, verbose=True)

    # Log training information
    log_training_info(train_dataloader, trajs, lit_model, log=log)

    # ----------------------------------------
    # TRAIN MODEL
    # ----------------------------------------
    train_model(
        cfg,
        lit_model,
        train_dataloader,
        val_dataloader,
        name,
        project,
        entity=entity,
        test_dataloaders=heldout_dataloader,
        test_condition_names=test_condition_names,
        diagnostic_images=diagnostic_images,
        jacobian_diagnostic_values=jacobian_diagnostic_values,
        jacobian_diagnostic_dir=jacobian_diagnostic_dir,
        verification_output=verification_output,
        results_output=results_output,
    )


if __name__ == "__main__":
    train_jacobians()

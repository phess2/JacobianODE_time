"""Trajectory generation for JacobianODE."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import pickle
import tempfile
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from ..custom_data import validate_data_shape

logger = logging.getLogger(__name__)


def _trajectory_cache_path(cfg: DictConfig, data_save_dir: str) -> str:
    """Return a cache path that uniquely identifies generated trajectories."""
    filename = os.path.join(
        data_save_dir,
        f"{cfg.data.flow._target_}_"
        f"{cfg.data.trajectory_params.n_periods}periods_"
        f"{cfg.data.trajectory_params.pts_per_period}ptsperperiod_"
        f"{cfg.data.trajectory_params.method}_"
        f"noise_{float(cfg.data.trajectory_params.noise):.2f}_"
        f"num_ics_{cfg.data.trajectory_params.num_ics}_"
        f"random_state_{cfg.data.flow.random_state}.pkl",
    )
    if cfg.data.flow._target_.endswith(
        (
            "ForcedDuffing",
            "LinearForcedOscillator",
            "LinearForcedFourierOscillator",
            "LinearForcedQuadratureOscillator",
            "LinearForcedPhaseOscillator",
            "LinearForcedFourierPhaseOscillator",
        )
    ):
        payload = {
            "flow": OmegaConf.to_container(cfg.data.flow, resolve=True),
            "trajectory_params": OmegaConf.to_container(
                cfg.data.trajectory_params, resolve=True
            ),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        filename = filename.removesuffix(".pkl") + f"_config_{digest}.pkl"
    return filename


def _atomic_pickle_dump(value: Any, filename: str) -> None:
    """Write a pickle atomically so concurrent jobs cannot observe partial data."""
    fd, temporary = tempfile.mkstemp(
        dir=os.path.dirname(filename), prefix=f".{os.path.basename(filename)}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as file:
            pickle.dump(value, file)
        os.replace(temporary, filename)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def make_trajectories(
    cfg: DictConfig,
    save_dir: Optional[str] = None,
    verbose: bool = False,
    data: Optional[np.ndarray] = None,
    dt: Optional[float] = None,
) -> Tuple[Optional[Any], Dict[str, Any], float]:
    """Generate trajectories for training based on the configuration.

    Creates trajectories either from dynamical systems (dysts), custom data
    sources based on the config, or directly from provided in-memory data.

    Args:
        cfg: Configuration object containing trajectory parameters.
        save_dir: Directory to save trajectory data. Defaults to None.
        verbose: Whether to print progress information. Defaults to False.
        data: Optional numpy array of shape (trials, time, dimensions) to use
            directly instead of loading from config. When provided, bypasses
            Hydra instantiation of dataset_loader.
        dt: Time step between observations. Required when `data` is provided.

    Returns:
        Tuple of (eq, sol, dt) where:
            - eq: The equation/model object (None for custom data)
            - sol: Dictionary containing trajectory solutions with 'values' key
            - dt: Time step size

    Raises:
        ValueError: If data type is unknown, custom data validation fails,
            or data is provided without dt.

    Example:
        >>> # From config (file-based)
        >>> cfg = load_config()
        >>> cfg = initialize_config(cfg)
        >>> eq, sol, dt = make_trajectories(cfg, verbose=True)

        >>> # From in-memory array (programmatic)
        >>> cfg = load_config(overrides=["data=custom", "data.flow.dim=3"])
        >>> cfg = initialize_config(cfg)
        >>> eq, sol, dt = make_trajectories(cfg, data=my_array, dt=0.01)
    """
    # Handle in-memory data passed directly
    if data is not None:
        if dt is None:
            raise ValueError("When providing `data`, you must also provide `dt` (time step)")

        data = np.asarray(data)
        validate_data_shape(data, "Provided data")

        sol = {"values": data}
        eq = None

        # Validate dimension matches config if specified
        data_dim = data.shape[-1]
        if cfg.data.flow.dim is not None and cfg.data.flow.dim != data_dim:
            raise ValueError(
                f"Data dimension mismatch: config specifies data.flow.dim={cfg.data.flow.dim}, "
                f"but provided data has dimension {data_dim}. "
                f"Please update data.flow.dim to match your data."
            )

        if verbose:
            n_trials, n_time, n_dims = data.shape
            logger.info(
                f"Using provided data: {n_trials} trials, {n_time} timepoints, {n_dims} dimensions"
            )
            logger.info(f"Time step (dt): {dt}")

        return eq, sol, dt

    # Otherwise, load data based on config
    if cfg.data.data_type == "dysts":
        eq, sol, dt_loaded = make_dysts_trajectories(cfg, save_dir=save_dir, verbose=verbose)
        return eq, sol, dt_loaded
    elif cfg.data.data_type == "custom":
        eq = None
        sol, dt_loaded = instantiate(cfg.data.dataset_loader)

        # Validate custom data
        if "values" not in sol:
            raise ValueError(
                "Custom dataset loader must return (sol, dt) where sol is a dict "
                "containing a 'values' key with the trajectory data."
            )

        validate_data_shape(sol["values"], "Custom data")

        # Validate dimension matches config
        data_dim = sol["values"].shape[-1]
        if cfg.data.flow.dim is not None and cfg.data.flow.dim != data_dim:
            raise ValueError(
                f"Data dimension mismatch: config specifies data.flow.dim={cfg.data.flow.dim}, "
                f"but loaded data has dimension {data_dim}. "
                f"Please update data.flow.dim to match your data."
            )

        if verbose:
            n_trials, n_time, n_dims = sol["values"].shape
            logger.info(
                f"Loaded custom data: {n_trials} trials, {n_time} timepoints, {n_dims} dimensions"
            )
            logger.info(f"Time step (dt): {dt_loaded}")

        return eq, sol, dt_loaded
    else:
        raise ValueError(f"Unknown data type: {cfg.data.data_type}")


def make_dysts_trajectories(
    cfg: DictConfig,
    save_dir: Optional[str] = None,
    verbose: bool = False,
    save_file: bool = True,
) -> Tuple[Any, Dict[str, Any], float]:
    """Generate trajectories for dynamical systems.

    Creates and optionally saves trajectories for dynamical systems models.
    If saved data exists, it will be loaded instead of regenerating.

    Args:
        cfg: Configuration object containing dynamical system parameters.
        save_dir: Directory to save trajectory data. Defaults to None.
        verbose: Whether to print progress information. Defaults to False.
        save_file: Whether to save the generated trajectories. Defaults to True.

    Returns:
        Tuple of (eq, sol, dt) where:
            - eq: The dynamical system equation object
            - sol: Dictionary containing trajectory solutions
            - dt: Time step size

    Example:
        >>> cfg = load_config()
        >>> eq, sol, dt = make_dysts_trajectories(cfg, verbose=True)
        >>> print(f"dt = {dt}")
    """
    if save_dir is None:
        save_dir = cfg.training.logger.save_dir

    os.makedirs(save_dir, exist_ok=True)
    data_save_dir = os.path.join(save_dir, "dysts_data")

    if save_file:
        os.makedirs(data_save_dir, exist_ok=True)

    filename = _trajectory_cache_path(cfg, data_save_dir)

    if os.path.exists(filename):
        if verbose:
            logger.info(f"Saved data found at {filename}, loading eq")
        with open(filename, "rb") as f:
            ret = pickle.load(f)
        eq = ret["eq"]
        sol = ret["sol"]
        dt = ret["dt"]
    else:
        if verbose:
            logger.info(f"Saved data not found at {filename}, instantiating eq")
        eq = instantiate(cfg.data.flow)
        cfg.data.trajectory_params.verbose = verbose
        sol = eq.make_trajectory(**cfg.data.trajectory_params)
        dt = sol["dt"]
        if save_file:
            _atomic_pickle_dump({"eq": eq, "sol": sol, "dt": dt}, filename)

    return eq, sol, dt


def make_training_sampling_trajectories(
    cfg: DictConfig,
    save_dir: Optional[str] = None,
    verbose: bool = False,
    save_file: bool = True,
) -> Tuple[Any, Dict[str, Any], float]:
    """Generate an optional training-only trajectory-sampling condition.

    The ordinary development trajectories remain available for an unchanged
    validation split. Only the trajectory parameters nested under
    ``data.training_sampling`` are overlaid for this independent training set.
    """
    sampling = cfg.data.get("training_sampling")
    if sampling is None or not sampling.get("enabled", False):
        raise ValueError("An enabled data.training_sampling configuration is required")
    if cfg.data.data_type != "dysts":
        raise ValueError("Training-only trajectory sampling requires data_type='dysts'")

    training_cfg = copy.deepcopy(cfg)
    training_cfg.data.trajectory_params = OmegaConf.merge(
        OmegaConf.create(
            OmegaConf.to_container(
                training_cfg.data.trajectory_params,
                resolve=True,
            )
        ),
        OmegaConf.create(
            OmegaConf.to_container(
                sampling.trajectory_params,
                resolve=True,
            )
        ),
    )
    return make_dysts_trajectories(
        training_cfg,
        save_dir=save_dir,
        verbose=verbose,
        save_file=save_file,
    )


def make_heldout_test_trajectories(
    cfg: DictConfig,
    save_dir: Optional[str] = None,
    verbose: bool = False,
    heldout_config: Optional[DictConfig] = None,
) -> Tuple[Any, Dict[str, Any], float]:
    """Generate the paper benchmark's independent, clean held-out trajectories.

    The autonomous benchmark uses eight trajectories generated with seed 43. These
    trajectories are kept separate from the 32 development trajectories and are not
    passed through observation-noise postprocessing.
    """
    if cfg.data.data_type != "dysts":
        raise ValueError("Held-out benchmark trajectories require data_type='dysts'")
    test_config = heldout_config or cfg.data.get("heldout_test")
    if test_config is None or not test_config.enabled:
        raise ValueError("An enabled held-out test configuration is required")
    if float(test_config.obs_noise) != 0.0:
        raise ValueError("Paper benchmark held-out trajectories must be clean")

    test_cfg = copy.deepcopy(cfg)
    test_cfg.data.flow.random_state = int(test_config.random_state)
    test_cfg.data.trajectory_params.num_ics = int(test_config.num_ics)
    test_cfg.data.trajectory_params.noise = 0.0
    if "initial_phase_range" in test_config:
        test_cfg.data.trajectory_params.initial_phase_range = list(
            test_config.initial_phase_range
        )
    return make_dysts_trajectories(test_cfg, save_dir=save_dir, verbose=verbose)

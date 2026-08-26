"""DataLoader creation for JacobianODE."""

from __future__ import annotations

import copy
import inspect
import logging
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .splitting import TimeSeriesDataset, generate_train_and_test_sets

logger = logging.getLogger(__name__)


def balanced_full_trajectory_window_indices(
    *,
    trajectory_count: int,
    windows_per_trajectory: int,
    sample_count: int,
) -> np.ndarray:
    """Select deterministic, trajectory-balanced windows over the full duration.

    Window arrays produced by :func:`generate_train_and_test_sets` are ordered
    first by start time and then by trajectory.  Each trajectory therefore gets
    evenly spaced starts from the first through the last available window; any
    remainder is assigned deterministically to the lowest trajectory indices.
    """
    if trajectory_count <= 0 or windows_per_trajectory <= 0:
        raise ValueError("Trajectory and per-trajectory window counts must be positive")
    available_count = trajectory_count * windows_per_trajectory
    if sample_count <= 0 or sample_count > available_count:
        raise ValueError(
            "sample_count must be positive and no larger than the available "
            "training-window count"
        )

    base_count, extra_count = divmod(sample_count, trajectory_count)
    selected_indices = []
    for trajectory_index in range(trajectory_count):
        count = base_count + int(trajectory_index < extra_count)
        starts = np.linspace(
            0,
            windows_per_trajectory - 1,
            num=count,
            dtype=int,
        )
        selected_indices.extend(
            int(start) * trajectory_count + trajectory_index for start in starts
        )

    indices = np.asarray(selected_indices, dtype=np.int64)
    if indices.size != sample_count or np.unique(indices).size != sample_count:
        raise RuntimeError("Balanced training-window subsampling produced duplicates")
    return indices


def create_dataloaders(
    cfg: DictConfig,
    values: Union[np.ndarray, torch.Tensor, "TimeSeriesData"],
    verbose: bool = False,
    num_workers: int = 2,
    persistent_workers: bool = True,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Create PyTorch DataLoaders for training, validation, and testing.

    Generates DataLoader objects for continuous trajectory data, handling both
    training and validation sets.

    Args:
        cfg: Configuration object containing dataloader parameters.
        values: Input data to create dataloaders from. Shape: (n_traj, time, dim).
            Also accepts a :class:`~.types.TimeSeriesData` instance (uses its ``.values``).
        verbose: Whether to print progress information. Defaults to False.
        num_workers: Number of worker processes for data loading. Defaults to 2.
        persistent_workers: Keep workers alive between epochs. Defaults to True.
        pin_memory: Pin memory for faster GPU transfer. Defaults to True.

    Returns:
        Tuple of (train_dataloader, val_dataloader, test_dataloader, trajs) where:
            - train_dataloader: DataLoader for training data
            - val_dataloader: DataLoader for validation data
            - test_dataloader: DataLoader for test data
            - trajs: Dictionary containing trajectory information

    Example:
        >>> train_dl, val_dl, test_dl, trajs = create_dataloaders(cfg, values)
        >>> for batch in train_dl:
        ...     # batch shape: (batch_size, seq_length, dim)
        ...     pass

    Note:
        The function filters cfg.data.train_test_params to only include
        valid parameters for generate_train_and_test_sets.
    """
    # Unwrap TimeSeriesData if provided
    from .types import TimeSeriesData
    if isinstance(values, TimeSeriesData):
        values = values.values

    cfg.data.train_test_params.verbose = verbose

    # Filter to only valid parameters
    valid_keys = set(inspect.signature(generate_train_and_test_sets).parameters.keys())
    del_keys = [
        key
        for key in cfg.data.train_test_params.keys()
        if key not in valid_keys
    ]
    for key in del_keys:
        del cfg.data.train_test_params[key]

    train_dataset, val_dataset, test_dataset, trajs = generate_train_and_test_sets(
        values, **cfg.data.train_test_params
    )

    batch_size = cfg.training.batch_size

    # Create continuous trajectory dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )

    if verbose:
        logger.info(f"Created dataloaders:")
        logger.info(f"  Train: {len(train_dataset)} samples")
        logger.info(f"  Val: {len(val_dataset)} samples")
        logger.info(f"  Test: {len(test_dataset)} samples")
        logger.info(f"  Batch size: {batch_size}")

    return train_dataloader, val_dataloader, test_dataloader, trajs


def create_heldout_test_dataloader(
    cfg: DictConfig,
    values: Union[np.ndarray, torch.Tensor, "TimeSeriesData"],
    heldout_config: Optional[DictConfig] = None,
    num_workers: int = 2,
    persistent_workers: bool = True,
    pin_memory: bool = True,
) -> Tuple[DataLoader, Dict[str, Any]]:
    """Create evaluation windows from all independent held-out trajectories."""
    from .types import TimeSeriesData

    if isinstance(values, TimeSeriesData):
        values = values.values

    test_config = heldout_config or cfg.data.heldout_test
    _, _, test_dataset, trajs = generate_train_and_test_sets(
        values,
        seq_length=cfg.data.train_test_params.seq_length,
        seq_spacing=test_config.seq_spacing,
        train_percent=0.0,
        test_percent=1.0,
        split_by="time",
        dtype=cfg.data.train_test_params.dtype,
        delay_embedding_params=cfg.data.train_test_params.delay_embedding_params,
        verbose=False,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers and num_workers > 0,
        pin_memory=pin_memory,
    )
    return test_dataloader, trajs


def create_training_sampling_dataloaders(
    cfg: DictConfig,
    training_values: Union[np.ndarray, torch.Tensor, "TimeSeriesData"],
    reference_values: Union[np.ndarray, torch.Tensor, "TimeSeriesData"],
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Use all reset trajectories for training and the reference validation split.

    The reference data are split first using the ordinary seeded trajectory
    split. The returned validation and test loaders therefore remain identical
    to the baseline, while every independently reset trajectory is used only by
    the training loader.
    """
    _, reference_val, reference_test, reference_trajs = create_dataloaders(
        cfg,
        reference_values,
        **kwargs,
    )

    training_cfg = copy.deepcopy(cfg)
    training_cfg.data.train_test_params.train_percent = 1.0
    training_cfg.data.train_test_params.test_percent = 0.0
    training_cfg.data.train_test_params.split_by = "time"
    training_loader, _, _, training_trajs = create_dataloaders(
        training_cfg,
        training_values,
        **kwargs,
    )
    max_train_samples = cfg.data.training_sampling.get("max_train_samples")
    if max_train_samples is not None:
        window_selection = cfg.data.training_sampling.get(
            "window_selection",
            "balanced_full_trajectory",
        )
        if window_selection != "balanced_full_trajectory":
            raise ValueError(
                "data.training_sampling.window_selection must be "
                "'balanced_full_trajectory'"
            )
        available_train_samples = len(training_loader.dataset)
        sample_count = int(max_train_samples)
        if sample_count <= 0 or sample_count > available_train_samples:
            raise ValueError(
                "data.training_sampling.max_train_samples must be positive and no "
                "larger than the available training-window count"
            )
        if sample_count < available_train_samples:
            trajectory_count = int(training_values.shape[0])
            if available_train_samples % trajectory_count != 0:
                raise ValueError(
                    "Balanced window subsampling requires equal windows per trajectory"
                )
            windows_per_trajectory = available_train_samples // trajectory_count
            selected_indices = balanced_full_trajectory_window_indices(
                trajectory_count=trajectory_count,
                windows_per_trajectory=windows_per_trajectory,
                sample_count=sample_count,
            )
            training_loader = DataLoader(
                TimeSeriesDataset(training_loader.dataset.sequence[selected_indices]),
                batch_size=training_loader.batch_size,
                shuffle=True,
                num_workers=training_loader.num_workers,
                persistent_workers=training_loader.persistent_workers,
                pin_memory=training_loader.pin_memory,
            )
        training_trajs["available_train_samples"] = available_train_samples
        training_trajs["matched_train_samples"] = sample_count
    combined_trajs = dict(training_trajs)
    for key in ("val_trajs", "test_trajs", "val_inds", "test_inds"):
        combined_trajs[key] = reference_trajs[key]
    return training_loader, reference_val, reference_test, combined_trajs

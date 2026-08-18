"""Tests for the autonomous paper-benchmark data contract."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from hydra.utils import instantiate

from ..core import load_config, seed_everything
from ..data import create_dataloaders, create_heldout_test_dataloader
from ..data.processing import postprocess_data
from ..data.trajectory import (
    _trajectory_cache_path,
    make_heldout_test_trajectories,
)
from ..training.logging import make_run_info


def test_dysts_config_uses_paper_development_split():
    cfg = load_config(overrides=["data=dysts"])

    assert cfg.data.trajectory_params.num_ics == 32
    assert cfg.data.train_test_params.train_percent == pytest.approx(26 / 32)
    assert cfg.data.train_test_params.test_percent == 0.0
    assert cfg.data.heldout_test.random_state == 43
    assert cfg.data.heldout_test.num_ics == 8
    assert cfg.data.heldout_test.obs_noise == 0.0
    assert cfg.data.cache_dir is None


def test_development_split_is_exactly_26_train_6_validation():
    cfg = load_config(overrides=["data=dysts"])
    values = np.zeros((32, 40, 3))
    seed_everything(42)

    train, validation, test, trajectories = create_dataloaders(
        cfg,
        values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )

    assert trajectories["train_trajs"].sequence.shape == (26, 40, 3)
    assert trajectories["val_trajs"].sequence.shape == (6, 40, 3)
    assert trajectories["test_trajs"].sequence.shape == (0, 40, 3)
    assert len(train.dataset) == 26 * 15
    assert len(validation.dataset) == 6 * 15
    assert len(test.dataset) == 0


def test_heldout_loader_uses_all_eight_clean_trajectories():
    cfg = load_config(overrides=["data=dysts"])
    values = np.zeros((8, 40, 3))

    test, trajectories = create_heldout_test_dataloader(
        cfg,
        values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )

    assert trajectories["test_trajs"].sequence.shape == (8, 40, 3)
    assert len(test.dataset) == 16


def test_heldout_generation_uses_seed_43_and_does_not_mutate(monkeypatch):
    cfg = load_config(overrides=["data=dysts"])
    original = copy.deepcopy(cfg)
    captured = {}

    def fake_make_dysts(test_cfg, save_dir=None, verbose=False):
        captured["cfg"] = test_cfg
        captured["save_dir"] = save_dir
        return "equation", {"values": np.zeros((8, 40, 3))}, 0.1

    monkeypatch.setattr(
        "JacobianODE.jacobians.data.trajectory.make_dysts_trajectories",
        fake_make_dysts,
    )
    equation, solution, dt = make_heldout_test_trajectories(cfg, save_dir="/tmp/test")

    assert equation == "equation"
    assert solution["values"].shape[0] == 8
    assert dt == 0.1
    assert captured["cfg"].data.flow.random_state == 43
    assert captured["cfg"].data.trajectory_params.num_ics == 8
    assert captured["cfg"].data.trajectory_params.noise == 0.0
    assert cfg == original


def test_trajectory_cache_distinguishes_number_of_initial_conditions():
    cfg = load_config(overrides=["data=dysts"])
    path_32 = _trajectory_cache_path(cfg, "/tmp")
    cfg.data.trajectory_params.num_ics = 8
    path_8 = _trajectory_cache_path(cfg, "/tmp")

    assert path_32 != path_8
    assert "num_ics_32" in path_32
    assert "num_ics_8" in path_8


def test_wandb_environment_routes_all_runs_to_unified_project(monkeypatch):
    cfg = load_config(overrides=["data=dysts"])
    monkeypatch.setenv("WANDB_PROJECT", "JacobianODE-autonomous-benchmark")

    _, project = make_run_info(cfg)

    assert project == "JacobianODE-autonomous-benchmark"


def test_run_name_distinguishes_system_and_seed(monkeypatch):
    cfg = load_config(overrides=["data=dysts", "training.run_number=4"])
    monkeypatch.setenv("WANDB_PROJECT", "JacobianODE-autonomous-benchmark")

    name, _ = make_run_info(cfg)

    assert name.startswith("Lorenz__MLP__")
    assert "run_number_4" in name


def test_postprocessing_preserves_nominal_noise_fraction():
    cfg = load_config(overrides=["data=dysts", "data.postprocessing.obs_noise=0.01"])
    values = np.ones((2, 10, 3))

    postprocess_data(cfg, values)

    assert cfg.data.postprocessing.obs_noise == 0.01
    assert cfg.data.postprocessing.scaled_obs_noise == pytest.approx(0.01)


def test_neuralode_config_matches_paper_and_instantiates():
    cfg = load_config(overrides=["data=dysts", "model=neuralode"])
    cfg.model.params.input_dim = 3
    cfg.model.params.dt = 0.01

    model = instantiate(cfg.model.params)

    assert model.net.hidden_dims == [256, 1024, 2048, 2048]

"""Tests for the Appendix B.2 augmented forced-Duffing extension."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from ..core import initialize_config, load_config
from ..data import create_dataloaders, postprocess_data
from ..data.trajectory import _trajectory_cache_path
from ..lightning_base import _test_metric_prefix
from ..nonautonomous import (
    compute_augmented_jacobian_metrics,
    validate_forcing_phase_split,
)
from ..training import build_test_result_payload, compute_verification_summary


def test_forced_duffing_config_and_defaults():
    cfg = load_config(overrides=["data=forced_duffing"])
    initialized = initialize_config(cfg)
    equation = instantiate(cfg.data.flow)

    assert initialized.model.params.input_dim == 3
    assert equation.params == {
        "alpha": -1.0,
        "beta": 1.0,
        "delta": 0.2,
        "gamma": 0.3,
        "omega": 1.2,
    }
    assert equation.period == pytest.approx(2.0 * np.pi / 1.2)
    assert equation.dt == pytest.approx(0.005)
    assert equation.nonautonomous is True


def test_forced_duffing_rhs_and_analytic_jacobian():
    cfg = load_config(overrides=["data=forced_duffing"])
    equation = instantiate(cfg.data.flow)
    state = np.array([0.7, -0.25, 1.1])

    rhs = equation.rhs(state, 99.0)
    jacobian = equation.jac(state, 99.0)

    expected_rhs = np.array(
        [
            state[1],
            -0.2 * state[1] + state[0] - state[0] ** 3
            + 0.3 * np.cos(1.2 * state[2]),
            1.0,
        ]
    )
    expected_jacobian = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0 - 3.0 * state[0] ** 2, -0.2, -0.36 * np.sin(1.2 * state[2])],
            [0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_allclose(rhs, expected_rhs)
    np.testing.assert_allclose(jacobian, expected_jacobian)


def test_analytic_jacobian_matches_finite_difference_and_autograd():
    cfg = load_config(overrides=["data=forced_duffing"])
    equation = instantiate(cfg.data.flow)
    state = np.array([-0.4, 0.3, 2.2])
    epsilon = 1e-6
    numerical = np.column_stack(
        [
            (
                equation.rhs(state + epsilon * np.eye(3)[index], 0.0)
                - equation.rhs(state - epsilon * np.eye(3)[index], 0.0)
            )
            / (2.0 * epsilon)
            for index in range(3)
        ]
    )

    torch_state = torch.tensor(state, dtype=torch.float64, requires_grad=True)

    def torch_rhs(value):
        x, velocity, augmented_time = value
        return torch.stack(
            (
                velocity,
                -0.2 * velocity + x - x**3 + 0.3 * torch.cos(1.2 * augmented_time),
                torch.ones((), dtype=value.dtype),
            )
        )

    autograd = torch.autograd.functional.jacobian(torch_rhs, torch_state).numpy()
    analytic = equation.jac(state, 0.0)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(analytic, autograd, rtol=1e-12, atol=1e-12)


def test_forced_trajectories_are_deterministic_and_phase_diverse():
    cfg = load_config(overrides=["data=forced_duffing"])
    equation_a = instantiate(cfg.data.flow)
    equation_b = instantiate(cfg.data.flow)
    kwargs = {
        "n_periods": 1,
        "pts_per_period": 20,
        "resample": True,
        "return_times": True,
        "noise": 0.0,
        "num_ics": 5,
        "initial_state_ranges": [[-1.5, 1.5], [-0.5, 0.5]],
        "initial_phase_range": [0.0, 2.0 * np.pi],
        "method": "Radau",
        "standardize": False,
        "verbose": False,
    }
    values_a = equation_a.make_trajectory(**kwargs)["values"]
    values_b = equation_b.make_trajectory(**kwargs)["values"]

    assert values_a.shape == (5, 20, 3)
    np.testing.assert_allclose(values_a, values_b)
    assert np.unique(values_a[:, 0, :2], axis=0).shape[0] == 5
    assert np.unique(values_a[:, 0, 2]).shape[0] == 5
    elapsed = values_a[..., 2] - values_a[:, [0], 2]
    np.testing.assert_allclose(
        elapsed, np.broadcast_to(elapsed[[0]], elapsed.shape), atol=1e-10
    )
    np.testing.assert_allclose(elapsed[0], np.linspace(0.0, equation_a.period, 20))


def test_paper_matched_initial_conditions_are_gaussian_with_fixed_clock():
    cfg = load_config(overrides=["data=forced_duffing_paper"])
    equation = instantiate(cfg.data.flow)
    params = OmegaConf.to_container(cfg.data.trajectory_params, resolve=True)
    params.update(n_periods=1, pts_per_period=20, verbose=False)
    values = equation.make_trajectory(**params)["values"]

    expected_ics = np.random.default_rng(42).normal(0.0, 0.2, size=(32, 2))
    np.testing.assert_allclose(values[:, 0, :2], expected_ics)
    np.testing.assert_allclose(values[:, 0, 2], 0.0)
    np.testing.assert_allclose(values[0, :, 2], np.linspace(0.0, equation.period, 20))


def test_paper_matched_noise_uses_and_modifies_physical_state_only():
    cfg = initialize_config(
        load_config(
            overrides=[
                "+experiment=forced_duffing_paper_tuning",
                "data.postprocessing.obs_noise=0.1",
            ]
        )
    )
    raw = np.array(
        [[[3.0, 4.0, 1000.0], [0.0, 2.0, 2000.0]]], dtype=float
    )
    np.random.seed(42)
    noisy = postprocess_data(cfg, raw)
    expected_scale = np.mean([5.0, 2.0]) / np.sqrt(2.0)

    assert cfg.data.postprocessing.scaled_obs_noise == pytest.approx(
        0.1 * expected_scale
    )
    np.testing.assert_array_equal(noisy[..., 2], raw[..., 2])
    assert not np.array_equal(noisy[..., :2], raw[..., :2])


def test_paper_matched_split_and_tuning_final_data_contracts():
    tuning = initialize_config(
        load_config(overrides=["+experiment=forced_duffing_paper_tuning"])
    )
    final = initialize_config(
        load_config(overrides=["+experiment=forced_duffing_paper_final"])
    )
    assert OmegaConf.to_container(tuning.data, resolve=True) == OmegaConf.to_container(
        final.data, resolve=True
    )
    assert tuning.data.trajectory_params.initial_state_distribution == "normal"
    assert list(tuning.data.trajectory_params.initial_state_mean) == [0.0, 0.0]
    assert list(tuning.data.trajectory_params.initial_state_sd) == [0.2, 0.2]
    assert tuning.data.trajectory_params.initial_time == 0.0
    assert "initial_phase_range" not in tuning.data.trajectory_params
    assert list(tuning.data.postprocessing.noise_scale_indices) == [0, 1]
    assert list(tuning.data.postprocessing.noise_apply_indices) == [0, 1]
    assert tuning.data.postprocessing.normalize is False
    assert list(tuning.data.augmentation.state_order) == ["x", "v", "t"]
    assert tuning.model.params.output_dim == 9
    assert list(final.evaluation.test_conditions) == ["clean_heldout"]
    assert final.evaluation.selected_lambda_provenance.selected_lambdas == {
        "noise_0.01": 0.0,
        "noise_0.05": 1.0e-6,
        "noise_0.1": 1.0e-6,
    }
    assert final.evaluation.selected_lambda_provenance.selected_wandb_runs == {
        "noise_0.01": "6af8bg6g",
        "noise_0.05": "x8gm73m4",
        "noise_0.1": "k09x2qvs",
    }
    assert "nonautonomous_duffing_paper_match" in tuning.training.logger.save_dir
    assert "outputs/nonautonomous_duffing/tuning" not in tuning.training.logger.save_dir

    values = np.zeros((32, 30, 3), dtype=float)
    _, _, _, trajs = create_dataloaders(
        tuning,
        values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    assert trajs["train_trajs"].sequence.shape[0] == 26
    assert trajs["val_trajs"].sequence.shape[0] == 6
    assert trajs["test_trajs"].sequence.shape[0] == 0


def test_forced_cache_distinguishes_oscillator_and_phase_parameters():
    cfg = load_config(overrides=["data=forced_duffing"])
    base_path = _trajectory_cache_path(cfg, "/tmp")
    cfg.data.flow.gamma = 0.4
    gamma_path = _trajectory_cache_path(cfg, "/tmp")
    cfg.data.trajectory_params.initial_phase_range = [0.0, np.pi]
    phase_path = _trajectory_cache_path(cfg, "/tmp")

    assert base_path != gamma_path
    assert gamma_path != phase_path
    assert "_config_" in base_path


def test_augmented_jacobian_metric_slices_and_acceptance():
    true = np.zeros((2, 3, 3))
    true[:, 0, 1] = 1.0
    true[:, 1, 0] = [-1.0, -2.0]
    true[:, 1, 1] = -0.2
    true[:, 1, 2] = [-0.3, 0.3]
    pred = 0.5 * true
    metrics = compute_augmented_jacobian_metrics(true, pred)

    assert metrics["full_nrmse"] == pytest.approx(0.5)
    assert metrics["physical_block_nrmse"] == pytest.approx(0.5)
    assert metrics["time_column_nrmse"] == pytest.approx(0.5)
    assert metrics["forcing_entry_nrmse"] == pytest.approx(0.5)
    assert metrics["forcing_entry_correlation"] == pytest.approx(1.0)
    assert metrics["forcing_entry_amplitude_ratio"] == pytest.approx(0.5)
    assert metrics["final_row_rms"] == pytest.approx(0.0)

    reported = {
        "test/trajectory/one_step_mse": 0.1,
        "test/persistence/full_mse": 0.2,
        "test/trajectory/physical_one_step_mse": 0.1,
        "test/persistence/physical_mse": 0.2,
        "test/jacobian/full_nrmse": metrics["full_nrmse"],
        "test/jacobian/physical_block_nrmse": metrics["physical_block_nrmse"],
        "test/jacobian/forcing_entry_nrmse": metrics["forcing_entry_nrmse"],
        "test/jacobian/forcing_entry_correlation": metrics["forcing_entry_correlation"],
        "test/jacobian/forcing_entry_amplitude_ratio": metrics[
            "forcing_entry_amplitude_ratio"
        ],
        "test/jacobian/final_row_relative_rms": metrics["final_row_relative_rms"],
    }
    verification = compute_verification_summary(reported)
    assert verification["verification/all_pass"] is True


def test_final_config_preserves_training_defaults_and_selected_provenance():
    tuning = initialize_config(
        load_config(overrides=["+experiment=forced_duffing_tuning"])
    )
    final = initialize_config(load_config(overrides=["+experiment=forced_duffing_final"]))

    assert OmegaConf.to_container(final.model, resolve=True) == OmegaConf.to_container(
        tuning.model, resolve=True
    )
    assert final.training.batch_size == tuning.training.batch_size
    assert OmegaConf.to_container(
        final.training.trainer_params, resolve=True
    ) == OmegaConf.to_container(tuning.training.trainer_params, resolve=True)
    for key in (
        "optimizer",
        "optimizer_kwargs",
        "use_scheduler",
        "min_lr",
        "k_scale",
        "teacher_forcing_annealing",
        "gamma_teacher_forcing",
        "jacobianODEint_kwargs",
    ):
        assert final.training.lightning[key] == tuning.training.lightning[key]
    assert final.evaluation.selected_lambda_provenance.selected_lambdas == {
        "noise_0.01": 1.0e-4,
        "noise_0.05": 1.0,
        "noise_0.1": 1.0,
    }


def test_final_phase_split_is_disjoint_and_paired():
    cfg = load_config(overrides=["+experiment=forced_duffing_final"])
    split = cfg.evaluation.forcing_phase_split
    validate_forcing_phase_split(split)

    ordinary_cfg = cfg.evaluation.test_conditions.ordinary_heldout
    heldout_cfg = cfg.evaluation.test_conditions.heldout_phase
    equation_a = instantiate(cfg.data.flow)
    equation_b = instantiate(cfg.data.flow)
    common = {
        "n_periods": 1,
        "pts_per_period": 20,
        "resample": True,
        "return_times": True,
        "noise": 0.0,
        "num_ics": 5,
        "initial_state_ranges": [[-1.5, 1.5], [-0.5, 0.5]],
        "method": "Radau",
        "standardize": False,
        "verbose": False,
    }
    ordinary = equation_a.make_trajectory(
        **common, initial_phase_range=ordinary_cfg.initial_phase_range
    )["values"]
    heldout = equation_b.make_trajectory(
        **common, initial_phase_range=heldout_cfg.initial_phase_range
    )["values"]

    np.testing.assert_allclose(ordinary[:, 0, :2], heldout[:, 0, :2])
    ordinary_phase = equation_a.omega * ordinary[:, 0, 2]
    heldout_phase = equation_b.omega * heldout[:, 0, 2]
    assert np.all((ordinary_phase >= 0.0) & (ordinary_phase < np.pi))
    assert np.all((heldout_phase >= np.pi) & (heldout_phase < 2.0 * np.pi))
    np.testing.assert_allclose(heldout_phase - ordinary_phase, np.pi)

    overlapping = copy.deepcopy(split)
    overlapping.heldout_initial_phase_range = [np.pi / 2.0, 2.0 * np.pi]
    with pytest.raises(ValueError, match="overlap"):
        validate_forcing_phase_split(overlapping)


def test_final_heldout_phase_conditions_have_distinct_cache_keys():
    cfg = load_config(overrides=["+experiment=forced_duffing_final"])
    ordinary_cfg = copy.deepcopy(cfg)
    heldout_cfg = copy.deepcopy(cfg)
    ordinary_cfg.data.flow.random_state = 43
    heldout_cfg.data.flow.random_state = 43
    ordinary_cfg.data.trajectory_params.initial_phase_range = list(
        cfg.evaluation.test_conditions.ordinary_heldout.initial_phase_range
    )
    heldout_cfg.data.trajectory_params.initial_phase_range = list(
        cfg.evaluation.test_conditions.heldout_phase.initial_phase_range
    )
    assert _trajectory_cache_path(ordinary_cfg, "/tmp") != _trajectory_cache_path(
        heldout_cfg, "/tmp"
    )


def test_named_test_metric_namespaces_and_result_serialization():
    cfg = initialize_config(load_config(overrides=["+experiment=forced_duffing_final"]))
    names = ["ordinary_heldout", "heldout_phase"]
    assert _test_metric_prefix(names, 0) == "test/ordinary_heldout"
    assert _test_metric_prefix(names, 1) == "test/heldout_phase"
    assert _test_metric_prefix(None, 0) == "test"

    results = [
        {"test/ordinary_heldout/trajectory/free_run_mse": 1.25},
        {"test/heldout_phase/jacobian/full_nrmse": 0.5},
    ]
    payload = build_test_result_payload(
        cfg, results, names, wandb_run_id="abc123", wandb_run_name="final-run"
    )
    assert payload["wandb"]["run_id"] == "abc123"
    assert payload["experiment"]["model_initialization_seed"] == 42
    assert payload["conditions"]["ordinary_heldout"] == {
        "trajectory/free_run_mse": 1.25
    }
    assert payload["conditions"]["heldout_phase"] == {
        "jacobian/full_nrmse": 0.5
    }

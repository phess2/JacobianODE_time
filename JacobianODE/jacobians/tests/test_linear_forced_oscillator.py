"""Tests for the structured linear periodically forced baseline."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from ..core import initialize_config, load_config
from ..data import (
    create_dataloaders,
    create_training_sampling_dataloaders,
    make_training_sampling_trajectories,
    postprocess_data,
)
from ..data.dataloaders import balanced_full_trajectory_window_indices
from ..lightning_base import _add_observation_noise, _prepare_trajectory_inputs
from ..nonautonomous import (
    compute_augmented_jacobian_metrics,
    compute_explicit_forcing_jacobian_metrics,
    save_jacobian_entry_comparison,
)


def test_linear_forced_rhs_and_analytic_jacobian_match_finite_difference():
    cfg = load_config(overrides=["data=linear_forced_oscillator"])
    equation = instantiate(cfg.data.flow)
    state = np.array([0.7, -0.25, 1.1])
    analytic = equation.jac(state, 99.0)
    expected = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, -0.2, -0.36 * np.sin(1.2 * state[2])],
            [0.0, 0.0, 0.0],
        ]
    )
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

    np.testing.assert_allclose(analytic, expected)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-7)


def test_explicit_forcing_rhs_and_constant_jacobian_match_finite_difference():
    cfg = load_config(overrides=["data=linear_forced_quadrature_oscillator"])
    equation = instantiate(cfg.data.flow)
    state = np.array([0.7, -0.25, 0.13, -0.27])
    analytic = equation.jac(state, 99.0)
    expected = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, -0.2, 1.0, 0.0],
            [0.0, 0.0, 0.0, -1.2],
            [0.0, 0.0, 1.2, 0.0],
        ]
    )
    epsilon = 1e-6
    numerical = np.column_stack(
        [
            (
                equation.rhs(state + epsilon * np.eye(4)[index], 0.0)
                - equation.rhs(state - epsilon * np.eye(4)[index], 0.0)
            )
            / (2.0 * epsilon)
            for index in range(4)
        ]
    )

    np.testing.assert_allclose(analytic, expected)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-7)


def test_exact_phase_rhs_and_constant_jacobian_match_requested_matrix():
    cfg = load_config(overrides=["data=linear_forced_phase_oscillator"])
    equation = instantiate(cfg.data.flow)
    state = np.array([0.7, -0.25, np.cos(0.4), np.sin(0.4)])
    analytic = equation.jac(state, 99.0)
    expected = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, -0.2, 0.3, 0.0],
            [0.0, 0.0, 0.0, -1.2],
            [0.0, 0.0, 1.2, 0.0],
        ]
    )
    epsilon = 1e-6
    numerical = np.column_stack(
        [
            (
                equation.rhs(state + epsilon * np.eye(4)[index], 0.0)
                - equation.rhs(state - epsilon * np.eye(4)[index], 0.0)
            )
            / (2.0 * epsilon)
            for index in range(4)
        ]
    )

    np.testing.assert_array_equal(analytic, expected)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-7)


def test_fourier_phase_polynomial_and_ambient_jacobian_are_exact():
    cfg = load_config(overrides=["data=linear_forced_fourier_phase_oscillator"])
    equation = instantiate(cfg.data.flow)
    state = np.array([0.7, -0.25, 0.63, -0.27])
    analytic = equation.jac(state, 99.0)
    epsilon = 1.0e-6
    numerical = np.column_stack(
        [
            (
                equation.rhs(state + epsilon * np.eye(4)[index], 0.0)
                - equation.rhs(state - epsilon * np.eye(4)[index], 0.0)
            )
            / (2.0 * epsilon)
            for index in range(4)
        ]
    )

    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(
        analytic[2:],
        np.array([[0.0, 0.0, 0.0, -0.8], [0.0, 0.0, 0.8, 0.0]]),
    )


def test_fourier_phase_forcing_matches_direct_time_series_on_unit_circle():
    phase = instantiate(
        load_config(overrides=["data=linear_forced_fourier_phase_oscillator"]).data.flow
    )
    raw = instantiate(
        load_config(overrides=["data=linear_forced_fourier_oscillator"]).data.flow
    )
    times = np.linspace(-2.0, 10.0, 101)
    for time in times:
        raw_state = np.array([0.0, 0.0, time])
        phase_state = np.array(
            [0.0, 0.0, np.cos(phase.omega * time), np.sin(phase.omega * time)]
        )
        assert phase.rhs(phase_state, 0.0)[1] == pytest.approx(
            raw.rhs(raw_state, 0.0)[1], abs=2e-15
        )


def test_fourier_coefficients_are_seeded_once_and_match_prior_forcing_rms():
    equation = instantiate(
        load_config(overrides=["data=linear_forced_fourier_phase_oscillator"]).data.flow
    )
    rng = np.random.default_rng(2026)
    harmonics = np.arange(1, 5, dtype=float)
    raw_cosine = rng.normal(0.0, 1.0 / harmonics)
    raw_sine = rng.normal(0.0, 1.0 / harmonics)
    scale = 0.3 / np.sqrt(np.sum(raw_cosine**2 + raw_sine**2))

    assert equation.omega == pytest.approx(0.8)
    assert equation.forcing_seed == 2026
    assert equation.harmonic_count == 4
    assert equation.coefficient_scale == pytest.approx(scale)
    np.testing.assert_array_equal(equation.cosine_coefficients, raw_cosine * scale)
    np.testing.assert_array_equal(equation.sine_coefficients, raw_sine * scale)
    assert np.sqrt(
        0.5
        * np.sum(
            equation.cosine_coefficients**2 + equation.sine_coefficients**2
        )
    ) == pytest.approx(0.3 / np.sqrt(2.0))


def test_explicit_forcing_trajectory_matches_time_augmented_physical_solution():
    raw = instantiate(load_config(overrides=["data=linear_forced_oscillator"]).data.flow)
    explicit = instantiate(
        load_config(overrides=["data=linear_forced_quadrature_oscillator"]).data.flow
    )
    common = {
        "n_periods": 1,
        "pts_per_period": 40,
        "resample": True,
        "method": "Radau",
        "return_times": True,
        "num_ics": 3,
        "initial_state_distribution": "normal",
        "initial_state_mean": [0.0, 0.0],
        "initial_state_sd": [0.2, 0.2],
        "initial_time": 0.0,
        "noise": 0.0,
    }
    raw_values = raw.make_trajectory(**common)["values"]
    explicit_values = explicit.make_trajectory(**common)["values"]

    assert explicit_values.shape == (3, 40, 4)
    # The two equivalent systems are integrated in different dimensions, so
    # Radau selects slightly different internal steps and tolerances.
    np.testing.assert_allclose(
        explicit_values[..., :2], raw_values[..., :2], rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        np.square(explicit_values[..., 2]) + np.square(explicit_values[..., 3]),
        0.3**2,
        rtol=3e-4,
        atol=1e-8,
    )


def test_exact_phase_trajectory_is_raw_time_solution_with_unit_circle_transform():
    raw = instantiate(load_config(overrides=["data=linear_forced_oscillator"]).data.flow)
    phase = instantiate(
        load_config(overrides=["data=linear_forced_phase_oscillator"]).data.flow
    )
    common = {
        "n_periods": 1,
        "pts_per_period": 40,
        "resample": True,
        "method": "Radau",
        "return_times": True,
        "num_ics": 3,
        "initial_state_distribution": "normal",
        "initial_state_mean": [0.0, 0.0],
        "initial_state_sd": [0.2, 0.2],
        "initial_time": 0.0,
        "noise": 0.0,
    }
    raw_solution = raw.make_trajectory(**common)
    phase_solution = phase.make_trajectory(**common)
    raw_values = raw_solution["values"]
    phase_values = phase_solution["values"]

    np.testing.assert_array_equal(phase_values[..., :2], raw_values[..., :2])
    np.testing.assert_array_equal(
        phase_values[..., 2], np.cos(phase.omega * raw_values[..., 2])
    )
    np.testing.assert_array_equal(
        phase_values[..., 3], np.sin(phase.omega * raw_values[..., 2])
    )
    np.testing.assert_allclose(
        np.square(phase_values[..., 2]) + np.square(phase_values[..., 3]),
        1.0,
        rtol=0.0,
        atol=4.0 * np.finfo(np.float64).eps,
    )


def test_observation_noise_changes_physical_state_only_and_checks_clock():
    cfg = initialize_config(
        load_config(
            overrides=[
                "data=linear_forced_oscillator",
                "data.postprocessing.obs_noise=0.1",
            ]
        )
    )
    clean = np.array([[[3.0, 4.0, 10.0], [1.0, -2.0, 10.5]]])
    np.random.seed(42)
    noisy = postprocess_data(cfg, clean)

    assert not np.array_equal(noisy[..., :2], clean[..., :2])
    np.testing.assert_array_equal(noisy[..., 2], clean[..., 2])

    cfg.data.postprocessing.noise_apply_indices = [0, 1, 2]
    with pytest.raises(ValueError, match="augmented time"):
        postprocess_data(cfg, clean)

    clean_tensor = torch.as_tensor(clean)
    torch.manual_seed(42)
    noisy_tensor = _add_observation_noise(
        clean_tensor,
        0.1,
        noise_indices=[0, 1],
        time_index=2,
    )
    assert not torch.equal(noisy_tensor[..., :2], clean_tensor[..., :2])
    assert torch.equal(noisy_tensor[..., 2], clean_tensor[..., 2])

    with pytest.raises(ValueError, match="exclude augmented time"):
        _add_observation_noise(
            clean_tensor,
            0.1,
            noise_indices=[0, 1, 2],
            time_index=2,
        )


def test_short_reset_training_perturbation_is_physical_only_and_scaled_once():
    cfg = initialize_config(
        load_config(
            overrides=["+experiment=linear_forced_short_resets_training_noise"]
        )
    )
    reference = np.array([[[30.0, 40.0, 1000.0]]], dtype=float)
    training = np.array([[[3.0, 4.0, 2000.0]]], dtype=float)

    postprocess_data(cfg, reference, scale_training_perturbation=False)
    assert cfg.training.lightning.obs_noise_scale == pytest.approx(0.05)
    postprocess_data(cfg, training, scale_training_perturbation=True)
    expected_scale = 0.05 * 5.0 / np.sqrt(2.0)
    assert cfg.training.lightning.obs_noise_scale == pytest.approx(expected_scale)

    clean = torch.as_tensor(
        [[[3.0, 4.0, 2000.0], [1.0, -2.0, 2000.5]]], dtype=torch.float64
    )
    torch.manual_seed(42)
    perturbed, label = _prepare_trajectory_inputs(
        clean,
        cfg.training.lightning.obs_noise_scale,
        noise_indices=[0, 1],
        time_index=2,
    )
    assert not torch.equal(perturbed[..., 0], clean[..., 0])
    assert not torch.equal(perturbed[..., 1], clean[..., 1])
    assert torch.equal(perturbed[..., 2], clean[..., 2])
    assert torch.equal(label, clean)
    assert torch.equal(clean, label)


def test_short_reset_training_noise_config_preserves_clean_evaluation_contract():
    clean = initialize_config(
        load_config(overrides=["+experiment=linear_forced_short_resets"])
    )
    noisy_training = initialize_config(
        load_config(
            overrides=["+experiment=linear_forced_short_resets_training_noise"]
        )
    )

    assert noisy_training.training.lightning.training_perturbation_fraction == 0.05
    assert noisy_training.data.postprocessing.obs_noise == 0.0
    assert noisy_training.data.trajectory_params.noise == 0.0
    assert list(noisy_training.data.postprocessing.noise_scale_indices) == [0, 1]
    assert list(noisy_training.data.postprocessing.noise_apply_indices) == [0, 1]
    assert noisy_training.data.augmentation.time_index == 2
    assert noisy_training.data.heldout_test.obs_noise == 0.0
    assert noisy_training.evaluation.test_conditions.clean_heldout.obs_noise == 0.0
    assert noisy_training.data.training_sampling == clean.data.training_sampling
    assert noisy_training.data.train_test_params == clean.data.train_test_params
    assert noisy_training.model == clean.model


def test_structured_model_learns_six_outputs_and_returns_exact_zero_row():
    cfg = initialize_config(load_config(overrides=["+experiment=linear_forced_baseline"]))
    model = instantiate(cfg.model.params)
    batch = torch.randn(4, 7, 3)
    output = model(batch).reshape(4, 7, 3, 3)

    assert model.layers[-1].out_features == 6
    assert output.shape == (4, 7, 3, 3)
    assert torch.equal(output[..., 2, :], torch.zeros_like(output[..., 2, :]))

    loss = output.square().sum()
    loss.backward()
    assert model.layers[-1].weight.grad is not None


def test_explicit_forcing_model_learns_physical_rows_and_fixes_generator_rows():
    cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_explicit_forcing"])
    )
    model = instantiate(cfg.model.params)
    batch = torch.randn(4, 7, 4)
    output = model(batch).reshape(4, 7, 4, 4)
    expected_rows = torch.tensor(
        [[0.0, 0.0, 0.0, -1.2], [0.0, 0.0, 1.2, 0.0]]
    )

    assert cfg.data.flow._target_.endswith("LinearForcedQuadratureOscillator")
    assert cfg.model.params.output_dim == 16
    assert model.layers[-1].out_features == 8
    assert output.shape == (4, 7, 4, 4)
    torch.testing.assert_close(
        output[..., 2:, :],
        expected_rows.expand_as(output[..., 2:, :]),
        rtol=0.0,
        atol=0.0,
    )

    loss = output[..., :2, :].square().sum()
    loss.backward()
    assert model.layers[-1].weight.grad is not None


def test_exact_phase_model_learns_only_top_rows_and_fixes_phase_generator():
    cfg = initialize_config(load_config(overrides=["+experiment=linear_forced_phase"]))
    model = instantiate(cfg.model.params)
    batch = torch.randn(4, 7, 4)
    output = model(batch).reshape(4, 7, 4, 4)
    expected_rows = torch.tensor(
        [[0.0, 0.0, 0.0, -1.2], [0.0, 0.0, 1.2, 0.0]]
    )

    assert cfg.data.flow._target_.endswith("LinearForcedPhaseOscillator")
    assert list(cfg.data.augmentation.state_order) == ["x", "v", "c", "s"]
    assert "time_index" not in cfg.data.augmentation
    assert cfg.data.postprocessing.obs_noise == 0.0
    assert list(cfg.data.postprocessing.noise_apply_indices) == [0, 1]
    assert model.layers[-1].out_features == 8
    assert "fixed_final_jacobian_rows" not in dict(model.named_parameters())
    assert "fixed_final_jacobian_rows" in dict(model.named_buffers())
    torch.testing.assert_close(
        output[..., 2:, :],
        expected_rows.expand_as(output[..., 2:, :]),
        rtol=0.0,
        atol=0.0,
    )

    output.square().sum().backward()
    assert model.layers[-1].weight.grad is not None


def test_fourier_phase_model_learns_only_top_rows_and_has_fixed_buffers():
    cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_fourier_phase"])
    )
    model = instantiate(cfg.model.params)
    batch = torch.randn(4, 7, 4)
    output = model(batch).reshape(4, 7, 4, 4)
    fixed = torch.tensor(
        [[0.0, 0.0, 0.0, -0.8], [0.0, 0.0, 0.8, 0.0]]
    )

    assert model.layers[-1].out_features == 8
    assert "fixed_final_jacobian_rows" not in dict(model.named_parameters())
    assert "fixed_final_jacobian_rows" in dict(model.named_buffers())
    torch.testing.assert_close(
        output[..., 2:, :],
        fixed.expand_as(output[..., 2:, :]),
        rtol=0.0,
        atol=0.0,
    )
    output.square().sum().backward()
    assert model.layers[-1].weight.grad is not None
    torch.testing.assert_close(
        model.fixed_final_jacobian_rows,
        fixed,
        rtol=0.0,
        atol=0.0,
    )


def test_fourier_raw_time_and_phase_experiments_are_matched_controls():
    phase = initialize_config(
        load_config(overrides=["+experiment=linear_forced_fourier_phase"])
    )
    raw = initialize_config(
        load_config(overrides=["+experiment=linear_forced_fourier_raw_time"])
    )

    for name in (
        "k",
        "c",
        "omega",
        "harmonic_count",
        "cosine_coefficients",
        "sine_coefficients",
        "forcing_seed",
        "coefficient_scale",
        "target_rms",
        "reference_amplitude",
        "random_state",
    ):
        assert phase.data.flow[name] == raw.data.flow[name]
    assert phase.data.trajectory_params == raw.data.trajectory_params
    assert phase.data.training_sampling.trajectory_params == raw.data.training_sampling.trajectory_params
    assert phase.data.postprocessing == raw.data.postprocessing
    assert phase.data.train_test_params == raw.data.train_test_params
    assert phase.evaluation.test_conditions == raw.evaluation.test_conditions
    assert phase.training.lightning == raw.training.lightning
    assert phase.training.trainer_params == raw.training.trainer_params
    assert phase.training.early_stopping == raw.training.early_stopping
    assert phase.data.trajectory_params.n_periods == 8
    assert phase.data.trajectory_params.pts_per_period == 150
    assert phase.data.training_sampling.trajectory_params.num_ics == 312
    assert phase.data.training_sampling.trajectory_params.pts_per_period == 100
    assert phase.data.training_sampling.trajectory_params.resample_dt == pytest.approx(
        0.052403547182481955
    )
    assert phase.data.postprocessing.obs_noise == 0.0
    assert list(phase.data.postprocessing.noise_apply_indices) == [0, 1]
    assert phase.model.params.hidden_dim == raw.model.params.hidden_dim
    assert phase.model.params.num_layers == raw.model.params.num_layers
    assert phase.model.params.activation == raw.model.params.activation
    assert phase.model.params.input_dim == 4
    assert raw.model.params.input_dim == 3
    assert phase.model.params.fixed_final_jacobian_rows is not None
    assert raw.model.params.zero_final_jacobian_row is True


def test_exact_phase_short_resets_match_raw_time_physical_training_data():
    phase_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_phase"])
    )
    raw_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_short_resets"])
    )
    _, phase_solution, phase_dt = make_training_sampling_trajectories(
        phase_cfg, save_file=False
    )
    _, raw_solution, raw_dt = make_training_sampling_trajectories(
        raw_cfg, save_file=False
    )
    phase_values = phase_solution["values"]
    raw_values = raw_solution["values"]

    assert phase_values.shape == (312, 100, 4)
    assert raw_values.shape == (312, 100, 3)
    assert phase_dt == pytest.approx(raw_dt)
    np.testing.assert_array_equal(phase_values[..., :2], raw_values[..., :2])
    np.testing.assert_array_equal(
        phase_values[..., 2], np.cos(1.2 * raw_values[..., 2])
    )
    np.testing.assert_array_equal(
        phase_values[..., 3], np.sin(1.2 * raw_values[..., 2])
    )
    np.testing.assert_allclose(
        np.square(phase_values[..., 2]) + np.square(phase_values[..., 3]),
        1.0,
        rtol=0.0,
        atol=4.0 * np.finfo(np.float64).eps,
    )


def test_explicit_forcing_metrics_use_constant_unit_sensitivity():
    cfg = load_config(overrides=["data=linear_forced_quadrature_oscillator"])
    equation = instantiate(cfg.data.flow)
    states = np.zeros((2, 5, 4))
    states[..., 2] = 0.3
    truth = equation.jac(states, np.arange(states.shape[1]))
    prediction = truth.copy()
    prediction[..., 1, 2] = 0.75
    metrics = compute_explicit_forcing_jacobian_metrics(truth, prediction)

    assert metrics["forcing_entry_true_mean"] == pytest.approx(1.0)
    assert metrics["forcing_entry_pred_mean"] == pytest.approx(0.75)
    assert metrics["forcing_entry_bias"] == pytest.approx(-0.25)
    assert metrics["forcing_entry_rmse"] == pytest.approx(0.25)
    assert metrics["forcing_entry_nrmse"] == pytest.approx(0.25)
    assert metrics["fixed_rows_max_abs_error"] == pytest.approx(0.0)


def test_explicit_forcing_short_resets_preserve_training_budget_and_phase_coverage():
    cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_explicit_forcing"])
    )
    _, solution, sampled_dt = make_training_sampling_trajectories(
        cfg,
        save_file=False,
    )
    values = solution["values"]
    initial = values[:, 0]
    phase = np.mod(np.arctan2(initial[:, 3], initial[:, 2]), 2.0 * np.pi)

    assert values.shape == (312, 100, 4)
    assert values.shape[0] * values.shape[1] == 26 * 1200
    assert sampled_dt == pytest.approx(0.052403547182481955)
    assert np.ptp(phase) > 0.95 * 2.0 * np.pi
    assert np.all(initial[:, :2] >= -1.0)
    assert np.all(initial[:, :2] <= 1.0)
    np.testing.assert_allclose(
        np.square(initial[:, 2]) + np.square(initial[:, 3]),
        0.3**2,
        rtol=1e-12,
        atol=1e-12,
    )


def test_linear_baseline_config_and_metric_outputs():
    cfg = initialize_config(load_config(overrides=["+experiment=linear_forced_baseline"]))
    assert cfg.data.trajectory_params.noise == 0.0
    assert cfg.data.postprocessing.obs_noise == 0.0
    assert list(cfg.data.postprocessing.noise_apply_indices) == [0, 1]
    assert cfg.model.params.zero_final_jacobian_row is True
    assert cfg.model.params.output_dim == 9

    equation = instantiate(cfg.data.flow)
    states = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2.4]])
    true = equation.jac(states, np.arange(2))
    metrics = compute_augmented_jacobian_metrics(true, true)
    assert metrics["forcing_entry_rmse"] == pytest.approx(0.0)
    assert metrics["forcing_entry_nrmse"] == pytest.approx(0.0)
    assert metrics["forcing_entry_r2"] == pytest.approx(1.0)
    assert metrics["forcing_entry_correlation"] == pytest.approx(1.0)
    assert metrics["learnable_block_rmse"] == pytest.approx(0.0)
    assert metrics["physical_block_rmse"] == pytest.approx(0.0)
    assert metrics["final_row_max_abs"] == pytest.approx(0.0)


def test_jacobian_entry_comparison_accepts_single_and_ensemble_predictions(tmp_path):
    time = np.linspace(0.0, 1.0, 12)
    states = np.zeros((2, 12, 3))
    states[..., 2] = time
    truth = np.zeros((2, 12, 3, 3))
    truth[..., 0, 1] = 1.0
    truth[..., 1, 0] = -1.0
    single_path = save_jacobian_entry_comparison(
        states,
        truth,
        truth + 0.1,
        tmp_path / "single.png",
        title="single",
    )
    ensemble_path = save_jacobian_entry_comparison(
        states,
        truth,
        np.stack((truth, truth + 0.2)),
        tmp_path / "ensemble.png",
        title="ensemble",
        shared_y_axis=True,
    )

    assert single_path.is_file()
    assert ensemble_path.is_file()


def test_jacobian_entry_comparison_rejects_mismatched_shapes(tmp_path):
    states = np.zeros((2, 5, 3))
    truth = np.zeros((2, 5, 3, 3))
    with pytest.raises(ValueError, match="Predictions must match"):
        save_jacobian_entry_comparison(
            states,
            truth,
            np.zeros((2, 5, 2, 2)),
            tmp_path / "invalid.png",
            title="invalid",
        )


def test_short_reset_config_changes_only_training_sampling_contract():
    baseline = initialize_config(
        load_config(overrides=["+experiment=linear_forced_baseline"])
    )
    resets = initialize_config(
        load_config(overrides=["+experiment=linear_forced_short_resets"])
    )

    assert resets.data.trajectory_params == baseline.data.trajectory_params
    assert resets.data.train_test_params == baseline.data.train_test_params
    assert resets.model == baseline.model
    assert resets.training.lightning == baseline.training.lightning
    assert resets.training.trainer_params == baseline.training.trainer_params
    assert resets.training.early_stopping == baseline.training.early_stopping
    assert resets.training.model_checkpoint == baseline.training.model_checkpoint
    sampling = resets.data.training_sampling.trajectory_params
    assert sampling.n_periods == 1
    assert sampling.pts_per_period == 100
    assert sampling.num_ics == 312
    assert sampling.initial_state_distribution == "uniform"
    assert list(sampling.initial_phase_range) == pytest.approx([0.0, 2.0 * np.pi])
    assert list(sampling.initial_cycle_range) == [0, 11]
    assert sampling.initial_time is None


def test_training_data_scaling_config_preserves_method_and_scales_budget():
    resets = initialize_config(
        load_config(overrides=["+experiment=linear_forced_short_resets"])
    )
    scaling = initialize_config(
        load_config(overrides=["+experiment=linear_forced_training_data_scaling"])
    )

    assert scaling.data_scale_multiplier == 1
    assert scaling.data.postprocessing == resets.data.postprocessing
    assert scaling.data.trajectory_params == resets.data.trajectory_params
    assert scaling.data.train_test_params == resets.data.train_test_params
    assert scaling.model == resets.model
    assert scaling.training.lightning == resets.training.lightning
    assert scaling.training.early_stopping == resets.training.early_stopping
    assert scaling.training.model_checkpoint == resets.training.model_checkpoint
    assert scaling.data.training_sampling.trajectory_params.num_ics == 312
    assert scaling.data.training_sampling.trajectory_params.hierarchical_random_streams
    assert scaling.training.trainer_params.limit_train_batches == pytest.approx(0.342)

    windows_per_trajectory = 100 - int(scaling.data.train_test_params.seq_length)
    one_x_batches = int(np.ceil(312 * windows_per_trajectory / 16))
    ten_x_batches = int(np.ceil(3120 * windows_per_trajectory / 16))
    twenty_x_batches = int(np.ceil(6240 * windows_per_trajectory / 16))
    assert int(one_x_batches * 0.342) == 500
    assert int(ten_x_batches * 0.342) == 5001
    assert int(twenty_x_batches * 0.342) == 10003


def test_hierarchical_short_reset_generation_is_exactly_nested():
    cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_training_data_scaling"])
    )
    equation = instantiate(cfg.data.flow)
    common = OmegaConf.to_container(
        cfg.data.training_sampling.trajectory_params, resolve=True
    )
    common.update(
        {
            "n_periods": 1,
            "pts_per_period": 8,
            "resample_dt": 0.05,
            "return_times": True,
        }
    )
    small = equation.make_trajectory(**dict(common, num_ics=4))["values"]
    large = equation.make_trajectory(**dict(common, num_ics=9))["values"]

    np.testing.assert_array_equal(small, large[:4])


def test_short_reset_generation_and_reference_validation_are_independent():
    cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_short_resets"])
    )
    _, reset_solution, reset_dt = make_training_sampling_trajectories(
        cfg,
        save_file=False,
    )
    reset_values = reset_solution["values"]
    assert reset_values.shape == (312, 100, 3)
    assert reset_values.shape[0] * reset_values.shape[1] == 26 * 1200
    phase = np.mod(float(cfg.data.flow.omega) * reset_values[:, 0, 2], 2.0 * np.pi)
    assert np.ptp(phase) > 0.95 * 2.0 * np.pi
    assert abs(np.corrcoef(reset_values[:, 0, 0], reset_values[:, 0, 1])[0, 1]) < 0.15
    assert np.all(reset_values[:, 0, :2] >= -1.0)
    assert np.all(reset_values[:, 0, :2] <= 1.0)
    forcing_period = 2.0 * np.pi / float(cfg.data.flow.omega)
    assert np.min(reset_values[..., 2]) >= 0.0
    assert np.max(reset_values[..., 2]) <= 12.0 * forcing_period
    assert np.max(reset_values[..., 2]) > 11.0 * forcing_period
    baseline_dt = (
        12.0 * (2.0 * np.pi / float(cfg.data.flow.omega)) / (12 * 100 - 1)
    )
    assert reset_dt == pytest.approx(baseline_dt)
    reset_duration_periods = (
        (reset_values.shape[1] - 1)
        * reset_dt
        / forcing_period
    )
    assert reset_duration_periods == pytest.approx(0.9908256880733946)

    reference = np.arange(32 * 30 * 3, dtype=float).reshape(32, 30, 3)
    training = np.arange(312 * 30 * 3, dtype=float).reshape(312, 30, 3)
    np.random.seed(42)
    _, expected_val, expected_test, expected_trajs = create_dataloaders(
        cfg,
        reference,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    np.random.seed(42)
    train_loader, val_loader, test_loader, trajs = create_training_sampling_dataloaders(
        cfg,
        training,
        reference,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )
    assert len(train_loader.dataset) == 312 * 5
    assert torch.equal(val_loader.dataset.sequence, expected_val.dataset.sequence)
    assert torch.equal(test_loader.dataset.sequence, expected_test.dataset.sequence)
    assert torch.equal(
        trajs["val_trajs"].sequence,
        expected_trajs["val_trajs"].sequence,
    )


def test_geometry_conditions_are_training_matched_and_change_only_sampling():
    passive = initialize_config(
        load_config(overrides=["+experiment=linear_forced_geometry_passive"])
    )
    xv = initialize_config(
        load_config(overrides=["+experiment=linear_forced_geometry_xv"])
    )
    xvt = initialize_config(
        load_config(overrides=["+experiment=linear_forced_geometry_xvt"])
    )

    for candidate in (xv, xvt):
        assert candidate.data.trajectory_params == passive.data.trajectory_params
        assert candidate.data.train_test_params == passive.data.train_test_params
        assert candidate.model == passive.model
        assert candidate.training.lightning == passive.training.lightning
        assert candidate.training.trainer_params == passive.training.trainer_params
        assert candidate.training.early_stopping == passive.training.early_stopping
        assert candidate.training.model_checkpoint == passive.training.model_checkpoint
        assert candidate.data.training_sampling.max_train_samples == 22500
    assert passive.data.training_sampling.trajectory_params.num_ics == 300
    assert list(xv.data.training_sampling.trajectory_params.branching_directions) == [
        "x",
        "v",
    ]
    assert list(xvt.data.training_sampling.trajectory_params.branching_directions) == [
        "x",
        "v",
        "t",
    ]
    assert xv.data.training_sampling.trajectory_params.anchor_count == 60
    assert xvt.data.training_sampling.trajectory_params.anchor_count == 60
    assert xv.data.training_sampling.trajectory_params.branching_perturbations.x == pytest.approx(
        xvt.data.training_sampling.trajectory_params.branching_perturbations.x
    )
    assert xv.data.training_sampling.trajectory_params.branching_perturbations.v == pytest.approx(
        xvt.data.training_sampling.trajectory_params.branching_perturbations.v
    )


def test_xvt_fixed_budget_disables_stopping_and_selects_forcing_checkpoint():
    reference = initialize_config(
        load_config(overrides=["+experiment=linear_forced_geometry_xvt"])
    )
    fixed = initialize_config(
        load_config(
            overrides=["+experiment=linear_forced_geometry_xvt_fixed_budget"]
        )
    )

    assert fixed.data == reference.data
    assert fixed.model == reference.model
    assert fixed.training.lightning == reference.training.lightning
    assert fixed.training.run_number == 1
    assert fixed.training.trainer_params.limit_train_batches == 500
    assert fixed.training.trainer_params.max_epochs == 100
    assert fixed.training.trainer_params.accumulate_grad_batches == 4
    assert fixed.training.early_stopping.enabled is False
    assert fixed.training.model_checkpoint.monitor == "val jac forcing_entry_rmse"
    assert fixed.training.model_checkpoint.mode == "min"
    assert fixed.training.model_checkpoint.save_top_k == 1
    assert "xvt_fixed_budget/seed_1" in fixed.training.logger.save_dir
    assert "xvt_fixed_budget/seed_1" in fixed.evaluation.results_output


def test_augmented_branching_uses_common_anchors_and_changes_forcing_phase():
    xv_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_geometry_xv"])
    )
    xvt_cfg = initialize_config(
        load_config(overrides=["+experiment=linear_forced_geometry_xvt"])
    )
    _, xv_solution, _ = make_training_sampling_trajectories(xv_cfg, save_file=False)
    equation, xvt_solution, _ = make_training_sampling_trajectories(
        xvt_cfg,
        save_file=False,
    )
    xv_starts = np.asarray(xv_solution["values"])[:, 0].reshape(60, 5, 3)
    xvt_starts = np.asarray(xvt_solution["values"])[:, 0].reshape(60, 7, 3)
    np.testing.assert_allclose(xv_starts, xvt_starts[:, :5])

    anchors = xvt_starts[:, 0]
    epsilon_x = float(
        xvt_cfg.data.training_sampling.trajectory_params.branching_perturbations.x
    )
    epsilon_v = float(
        xvt_cfg.data.training_sampling.trajectory_params.branching_perturbations.v
    )
    epsilon_t = float(
        xvt_cfg.data.training_sampling.trajectory_params.branching_perturbations.t
    )
    expected_displacements = np.array(
        [
            [0.0, 0.0, 0.0],
            [epsilon_x, 0.0, 0.0],
            [-epsilon_x, 0.0, 0.0],
            [0.0, epsilon_v, 0.0],
            [0.0, -epsilon_v, 0.0],
            [0.0, 0.0, epsilon_t],
            [0.0, 0.0, -epsilon_t],
        ]
    )
    np.testing.assert_allclose(
        xvt_starts - anchors[:, np.newaxis],
        np.broadcast_to(expected_displacements, xvt_starts.shape),
    )

    plus_rhs = equation.rhs(xvt_starts[:, 5], 0.0)
    minus_rhs = equation.rhs(xvt_starts[:, 6], 0.0)
    expected_difference = float(equation.amplitude) * (
        np.cos(float(equation.omega) * xvt_starts[:, 5, 2])
        - np.cos(float(equation.omega) * xvt_starts[:, 6, 2])
    )
    np.testing.assert_allclose(plus_rhs[:, 1] - minus_rhs[:, 1], expected_difference)
    assert np.max(np.abs(expected_difference)) > 0.1


def test_geometry_training_window_counts_are_exactly_matched():
    reference = np.zeros((32, 100, 3), dtype=float)
    for experiment, trajectory_count in (
        ("linear_forced_geometry_passive", 300),
        ("linear_forced_geometry_xv", 300),
        ("linear_forced_geometry_xvt", 420),
    ):
        cfg = initialize_config(load_config(overrides=[f"+experiment={experiment}"]))
        training = np.zeros((trajectory_count, 100, 3), dtype=float)
        train_loader, _, _, _ = create_training_sampling_dataloaders(
            cfg,
            training,
            reference,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
        )
        assert len(train_loader.dataset) == 22500
        assert train_loader.dataset.sequence.shape[0] == 22500


def test_xvt_long_trajectory_experiment_preserves_controlled_contracts():
    reference = initialize_config(
        load_config(
            overrides=["+experiment=linear_forced_geometry_xvt_fixed_budget"]
        )
    )
    long = initialize_config(
        load_config(
            overrides=[
                "+experiment=linear_forced_geometry_xvt_long_trajectories_fixed_budget"
            ]
        )
    )

    assert long.data.flow == reference.data.flow
    assert long.data.trajectory_params == reference.data.trajectory_params
    assert long.data.train_test_params == reference.data.train_test_params
    assert long.data.heldout_test == reference.data.heldout_test
    assert long.data.augmentation == reference.data.augmentation
    assert long.data.postprocessing == reference.data.postprocessing
    assert long.model == reference.model
    assert long.data.flow.random_state == 42
    assert long.data.trajectory_params.num_ics == 32
    assert long.data.train_test_params.train_percent == pytest.approx(26 / 32)
    assert long.data.train_test_params.test_percent == 0.0
    assert long.data.heldout_test.random_state == 43
    assert long.data.heldout_test.num_ics == 8
    assert long.data.heldout_test.obs_noise == 0.0
    assert long.training.run_number == 1
    assert long.data.flow.random_state + long.training.run_number == 43
    assert long.training.lightning.direct is True
    assert long.training.lightning.loop_closure_training is True
    assert long.training.lightning.loop_closure_weight == pytest.approx(1.0e-4)

    sampling = long.data.training_sampling
    trajectory = sampling.trajectory_params
    assert sampling.window_selection == "balanced_full_trajectory"
    assert trajectory.n_periods == 12
    assert trajectory.pts_per_period == 100
    assert trajectory.resample_dt == pytest.approx(
        reference.data.training_sampling.trajectory_params.resample_dt
    )
    assert trajectory.anchor_count == 60
    assert trajectory.num_ics == 420
    assert trajectory.include_anchor is True
    assert list(trajectory.branching_directions) == ["x", "v", "t"]
    assert list(trajectory.initial_state_ranges) == [[-1.0, 1.0], [-1.0, 1.0]]
    assert list(trajectory.initial_phase_range) == pytest.approx([0.0, 2.0 * np.pi])
    assert list(trajectory.initial_cycle_range) == [0, 11]
    assert trajectory.branching_perturbations.x == pytest.approx(0.027)
    assert trajectory.branching_perturbations.v == pytest.approx(0.028)
    assert trajectory.branching_perturbations.t == pytest.approx(np.pi / 12.0)

    assert long.data.flow._target_.endswith("LinearForcedOscillator")
    assert list(long.data.augmentation.state_order) == ["x", "v", "t"]
    assert long.data.augmentation.time_representation == "unwrapped"
    assert long.data.augmentation.physical_state_dim + 1 == 3
    assert float(long.data.trajectory_params.noise) == 0.0
    assert float(trajectory.noise) == 0.0
    assert float(long.data.postprocessing.obs_noise) == 0.0
    assert float(long.training.lightning.obs_noise_scale) == 0.0
    assert long.training.lightning.training_perturbation_fraction is None

    assert long.training.trainer_params.max_epochs == 100
    assert long.training.trainer_params.limit_train_batches == 500
    assert long.training.trainer_params.accumulate_grad_batches == 4
    assert long.training.batch_size == 16
    assert long.training.early_stopping.enabled is False
    assert long.training.model_checkpoint.monitor == "val jac forcing_entry_rmse"
    assert long.training.model_checkpoint.mode == "min"
    assert long.training.model_checkpoint.save_top_k == 1
    assert long.training.trajectory_model_checkpoint.monitor == "trajectory val_loss"
    assert long.training.trajectory_model_checkpoint.mode == "min"
    assert long.training.trajectory_model_checkpoint.save_top_k == 1
    available_windows = 420 * (12 * 100 - 25)
    assert available_windows == 493_500
    assert long.data.training_sampling.max_train_samples == 22_500
    assert int(np.ceil(22_500 / 16)) == 1_407
    assert 100 * 500 == 50_000
    assert 100 * 500 * 16 == 800_000
    assert 100 * 500 // 4 == 12_500

    unique_fragment = "xvt_long_12period_fixed_budget/seed_1"
    assert unique_fragment in long.training.logger.save_dir
    assert unique_fragment in long.evaluation.diagnostic_dir
    assert unique_fragment in long.evaluation.results_output
    assert long.training.logger.group == "linear-forced-xvt-long-12period-fixed-budget"


def test_xvt_long_branches_have_matched_geometry_and_twelve_period_duration():
    cfg = initialize_config(
        load_config(
            overrides=[
                "+experiment=linear_forced_geometry_xvt_long_trajectories_fixed_budget"
            ]
        )
    )
    equation, solution, sampled_dt = make_training_sampling_trajectories(
        cfg,
        save_file=False,
    )
    values = np.asarray(solution["values"])
    assert values.shape == (420, 1200, 3)

    forcing_period = 2.0 * np.pi / float(equation.omega)
    reference_dt = forcing_period * 12.0 / (12 * 100 - 1)
    assert sampled_dt == pytest.approx(reference_dt)
    np.testing.assert_allclose(
        values[:, -1, 2] - values[:, 0, 2],
        12.0 * forcing_period,
    )

    starts = values[:, 0].reshape(60, 7, 3)
    anchors = starts[:, 0]
    eps = cfg.data.training_sampling.trajectory_params.branching_perturbations
    expected_displacements = np.array(
        [
            [0.0, 0.0, 0.0],
            [float(eps.x), 0.0, 0.0],
            [-float(eps.x), 0.0, 0.0],
            [0.0, float(eps.v), 0.0],
            [0.0, -float(eps.v), 0.0],
            [0.0, 0.0, float(eps.t)],
            [0.0, 0.0, -float(eps.t)],
        ]
    )
    np.testing.assert_allclose(
        starts - anchors[:, np.newaxis],
        np.broadcast_to(expected_displacements, starts.shape),
    )
    assert np.all(anchors[:, :2] >= -1.0)
    assert np.all(anchors[:, :2] <= 1.0)
    phases = np.mod(float(equation.omega) * anchors[:, 2], 2.0 * np.pi)
    assert np.ptp(phases) > 0.9 * 2.0 * np.pi
    cycles = np.floor(float(equation.omega) * anchors[:, 2] / (2.0 * np.pi))
    assert np.min(cycles) == 0
    assert np.max(cycles) == 10
    assert np.max(values[..., 2]) > 12.0 * forcing_period
    assert np.max(values[..., 2]) < 23.0 * forcing_period + float(eps.t)


def test_xvt_long_window_selection_spans_every_complete_trajectory():
    trajectory_count = 420
    points_per_trajectory = 12 * 100
    sequence_length = 25
    windows_per_trajectory = points_per_trajectory - sequence_length
    sample_count = 22_500
    indices = balanced_full_trajectory_window_indices(
        trajectory_count=trajectory_count,
        windows_per_trajectory=windows_per_trajectory,
        sample_count=sample_count,
    )

    assert indices.shape == (sample_count,)
    assert np.unique(indices).size == sample_count
    starts = indices // trajectory_count
    trajectories = indices % trajectory_count
    for trajectory_index in range(trajectory_count):
        trajectory_starts = starts[trajectories == trajectory_index]
        assert trajectory_starts[0] == 0
        assert trajectory_starts[-1] == windows_per_trajectory - 1
        assert np.all(np.diff(trajectory_starts) > 0)
    assert np.count_nonzero(starts >= windows_per_trajectory // 2) > sample_count // 3

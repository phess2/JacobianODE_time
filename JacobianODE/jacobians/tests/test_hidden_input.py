"""Contracts for rectangular Jacobians and exogenous latent forcing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from torch import nn

from JacobianODE.jacobians.hidden_input.data import (
    DEFAULT_FREQUENCIES,
    evaluate_fourier_numpy,
)
from JacobianODE.jacobians.hidden_input.dynamics import (
    evaluate_fourier,
    line_integral,
    loop_closure_residual,
    native_base_derivative,
    native_rollout,
)
from JacobianODE.jacobians.hidden_input.models import AdditiveInputJacobian
from JacobianODE.jacobians.hidden_input.training import (
    alternating_train,
    infer_latent_coefficients,
    train_jacobian_phase,
)
from JacobianODE.jacobians.core import initialize_config, load_config
from JacobianODE.jacobians.jacobianODE import JacobianODE
from JacobianODE.jacobians.lightning_base import LitBase, loop_closure
from JacobianODE.models.mlp import LitMLP, MLP


ANALYTIC_JACOBIAN = torch.tensor(
    [[0.0, 1.0, 0.0], [-1.0, -0.2, 0.3]], dtype=torch.float64
)


class ConstantRectangularJacobian(nn.Module):
    coordinate_dim = 3
    derivative_dim = 2

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("matrix", ANALYTIC_JACOBIAN.clone())

    def jacobian(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.matrix.expand(*coordinates.shape[:-1], 2, 3)


def test_additive_model_has_rectangular_shape_and_no_u_derivative() -> None:
    model = AdditiveInputJacobian(
        input_direction="learned_normalized", hidden_dims=(8, 8), initial_g=(0.3, -0.4)
    )
    coordinates = torch.randn(5, 7, 3)
    jacobian = model.jacobian(coordinates)
    assert jacobian.shape == (5, 7, 2, 3)
    assert model(coordinates).shape == (5, 7, 6)
    assert model.derivative_dim == 2
    assert model.coordinate_dim == 3
    assert torch.allclose(torch.linalg.vector_norm(model.g), torch.tensor(1.0))


def test_config_distinguishes_coordinate_and_derivative_dimensions() -> None:
    config = load_config(
        overrides=[
            "data=custom",
            "data.flow.dim=2",
            "+data.coord_dim=3",
            "+data.derivative_dim=2",
        ]
    )
    initialized = initialize_config(config)
    assert initialized.model.params.input_dim == 3
    assert initialized.model.params.output_dim == 6


def test_lit_mlp_direct_reshape_supports_rectangular_jacobian() -> None:
    network = MLP(3, 4, 1, 6)
    network.coordinate_dim = 3
    network.derivative_dim = 2
    module = LitMLP(network, direct=True)
    assert module.compute_jacobians(torch.randn(2, 5, 3)).shape == (2, 5, 2, 3)


def test_rectangular_analytic_line_integral() -> None:
    model = ConstantRectangularJacobian()
    start = torch.tensor([[0.2, -0.5, 0.7]], dtype=torch.float64)
    end = torch.tensor([[1.1, 0.4, -0.2]], dtype=torch.float64)
    actual = line_integral(model, start, end, quadrature_order=4)
    expected = torch.matmul(ANALYTIC_JACOBIAN, (end - start).T).T
    assert actual.shape == (1, 2)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)


def test_native_jacobianode_h_accepts_rectangular_codomain() -> None:
    trajectory = torch.tensor(
        [[[0.0, 0.1, -0.2], [0.3, -0.4, 0.8]]], dtype=torch.float64
    )
    jacobian_ode = JacobianODE(
        trajectory,
        lambda coordinates, time: ANALYTIC_JACOBIAN.expand(
            *coordinates.shape[:-1], 2, 3
        ),
        dt=0.25,
        fit_spline=False,
        derivative_dim=2,
        derivative_coordinate_indices=(0, 1),
    )
    integral = jacobian_ode.H(
        torch.tensor(0.0),
        torch.tensor(0.25),
        x_s=trajectory[:, 0],
        x_t=trajectory[:, 1],
        inner_path="line",
        N=4,
    )
    expected = torch.matmul(
        ANALYTIC_JACOBIAN, (trajectory[:, 1] - trajectory[:, 0]).T
    ).T
    assert integral.shape == (1, 2)
    assert torch.allclose(integral, expected, atol=1e-12, rtol=1e-12)


def test_constant_rectangular_closed_loop_is_zero() -> None:
    model = ConstantRectangularJacobian()
    points = torch.randn(4, 9, 3, dtype=torch.float64)
    generator = torch.Generator().manual_seed(11)
    residual = loop_closure_residual(
        model,
        points,
        n_loops=7,
        n_loop_points=6,
        quadrature_order=4,
        generator=generator,
    )
    assert residual.shape == (7, 2)
    assert torch.max(torch.abs(residual)) < 1e-11


def test_existing_loop_closure_allocates_rectangular_residual() -> None:
    model = ConstantRectangularJacobian()
    points = torch.randn(3, 5, 3, dtype=torch.float64)
    residual = loop_closure(
        points,
        lambda coordinates, time: model.jacobian(coordinates),
        n_loops=3,
        n_loop_pts=4,
        loop_closure_interp_pts=2,
    )
    assert residual.shape == (3, 2)


def test_native_base_reconstruction_uses_physical_displacement() -> None:
    model = ConstantRectangularJacobian()
    coordinate_0 = torch.tensor([[0.1, -0.3, 0.7]], dtype=torch.float64)
    coordinate_1 = torch.tensor([[0.4, 0.2, -0.1]], dtype=torch.float64)
    expected_derivative = torch.tensor([[0.6, -0.9]], dtype=torch.float64)
    correction = line_integral(
        model, coordinate_0, coordinate_1, quadrature_order=4, node_weight=True
    )
    dt = torch.tensor([0.2], dtype=torch.float64)
    state_0 = coordinate_0[:, :2]
    state_1 = state_0 + dt[:, None] * (expected_derivative - correction)
    actual = native_base_derivative(
        model, coordinate_0, coordinate_1, state_0, state_1, dt
    )
    assert actual.shape == (1, 2)
    assert torch.allclose(actual, expected_derivative, atol=1e-12, rtol=1e-12)


def test_fourier_evaluation_at_arbitrary_times_matches_numpy() -> None:
    coefficients = torch.tensor(
        [[0.2, -0.1, 0.4, 0.7, -0.3, 0.6, 0.1, -0.2]], dtype=torch.float64
    )
    times = torch.tensor([[0.0, 0.137, 0.911, 2.345]], dtype=torch.float64)
    frequencies = torch.as_tensor(DEFAULT_FREQUENCIES)
    actual = evaluate_fourier(coefficients, times, frequencies)
    expected = evaluate_fourier_numpy(
        coefficients.numpy(), times.numpy(), DEFAULT_FREQUENCIES
    )
    assert torch.allclose(actual, torch.as_tensor(expected), atol=1e-12, rtol=1e-12)


def test_rk4_rollout_queries_exogenous_input_without_integrating_it() -> None:
    coefficients = np.asarray([[0.2, -0.1, 0.4, 0.7, -0.3, 0.6, 0.1, -0.2]])
    times = np.linspace(0.0, 0.2, 21)

    def rhs(time: float, state: np.ndarray) -> np.ndarray:
        forcing = evaluate_fourier_numpy(coefficients[0], np.asarray(time))
        return np.asarray([state[1], -state[0] - 0.2 * state[1] + 0.3 * forcing])

    truth = solve_ivp(
        rhs, (times[0], times[-1]), [0.2, -0.4], t_eval=times, rtol=1e-12, atol=1e-14
    ).y.T
    model = ConstantRectangularJacobian()
    predicted = native_rollout(
        model,
        torch.as_tensor(truth[None], dtype=torch.float64),
        torch.as_tensor(times[None], dtype=torch.float64),
        coefficients=torch.as_tensor(coefficients, dtype=torch.float64),
        frequencies=torch.as_tensor(DEFAULT_FREQUENCIES),
        quadrature_order=4,
    )
    assert predicted.shape == (1, times.size, 2)
    assert torch.max(
        torch.abs(predicted - torch.as_tensor(truth[None], dtype=torch.float64))
    ) < 2e-5


def test_trajectory_loss_has_gradient_into_fourier_coefficients() -> None:
    times = torch.linspace(0.0, 0.08, 9, dtype=torch.float64).unsqueeze(0)
    true_coefficients = torch.tensor(
        [[0.2, -0.1, 0.4, 0.7, -0.3, 0.6, 0.1, -0.2]], dtype=torch.float64
    )
    # A smooth nontrivial physical target is enough to exercise the native loss graph.
    states = torch.stack(
        (
            0.2 + 0.1 * times,
            -0.4 + 0.2 * times + 0.03 * torch.sin(3 * times),
        ),
        dim=-1,
    ).squeeze(-2)
    inferred = nn.Parameter(torch.zeros_like(true_coefficients))
    predicted = native_rollout(
        ConstantRectangularJacobian(),
        states,
        times,
        coefficients=inferred,
        frequencies=torch.as_tensor(DEFAULT_FREQUENCIES),
    )
    loss = torch.mean((predicted[:, 2:] - states[:, 2:]) ** 2)
    loss.backward()
    assert inferred.grad is not None
    assert torch.linalg.vector_norm(inferred.grad) > 0


def test_gtf_spectral_rule_receives_only_square_state_block(monkeypatch) -> None:
    seen = {}

    def fake_alpha(value: torch.Tensor) -> float:
        seen["shape"] = value.shape
        return 0.0

    monkeypatch.setattr("JacobianODE.jacobians.lightning_base.get_alpha_lyap", fake_alpha)
    module = LitBase(nn.Linear(3, 6), dt=0.1)
    module.eq = SimpleNamespace(physical_state_dim=2)
    module.update_alpha_teacher_forcing(torch.randn(4, 5, 2, 3), batch_idx=0)
    assert seen["shape"][-2:] == (2, 2)


def test_hidden_condition_rejects_true_coefficients_before_training() -> None:
    model = AdditiveInputJacobian(input_direction="known", hidden_dims=(4,))
    states = torch.zeros(2, 5, 2)
    times = torch.linspace(0, 0.4, 5)
    frequencies = torch.as_tensor(DEFAULT_FREQUENCIES, dtype=torch.float32)
    truth = torch.zeros(2, 8)
    with pytest.raises(AssertionError, match="must not receive true coefficients"):
        alternating_train(
            model,
            states,
            states,
            times,
            frequencies,
            {},
            condition="hidden_known_direction",
            model_seed=42,
            oracle_train_coefficients=truth,
            oracle_validation_coefficients=truth,
        )


def _tiny_training_config() -> dict[str, float | int | bool]:
    return {
        "coefficient_init_std": 0.05,
        "latent_learning_rate": 0.01,
        "sequence_length": 4,
        "batch_size": 2,
        "inference_teacher_forcing": 0.0,
        "quadrature_order": 2,
        "coefficient_l2": 1e-4,
        "gradient_clip": 1.0,
        "n_loops": 1,
        "n_loop_points": 3,
        "loop_closure_weight": 1e-4,
        "teacher_forcing_annealing": False,
    }


def test_latent_phase_does_not_update_frozen_jacobian() -> None:
    model = AdditiveInputJacobian(input_direction="known", hidden_dims=(4,))
    states = torch.randn(3, 5, 2) * 0.1
    times = torch.linspace(0, 0.04, 5)
    frequencies = torch.as_tensor(DEFAULT_FREQUENCIES, dtype=torch.float32)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    inferred, _ = infer_latent_coefficients(
        model,
        states,
        times,
        frequencies,
        _tiny_training_config(),
        seed=42,
        steps=2,
    )
    assert torch.linalg.vector_norm(inferred) > 0
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_jacobian_phase_does_not_update_frozen_coefficients() -> None:
    model = AdditiveInputJacobian(input_direction="known", hidden_dims=(4,))
    states = torch.randn(3, 5, 2) * 0.1
    times = torch.linspace(0, 0.04, 5)
    frequencies = torch.as_tensor(DEFAULT_FREQUENCIES, dtype=torch.float32)
    coefficients = torch.randn(3, 8) * 0.05
    before = coefficients.clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_jacobian_phase(
        model,
        optimizer,
        states,
        times,
        frequencies,
        _tiny_training_config(),
        coefficients=coefficients,
        steps=1,
        seed=42,
        alpha=0.0,
    )
    assert torch.equal(coefficients, before)
    assert coefficients.grad is None

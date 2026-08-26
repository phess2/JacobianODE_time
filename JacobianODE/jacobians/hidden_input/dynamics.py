"""Native path-integral dynamics with a non-integrated exogenous coordinate."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


def evaluate_fourier(
    coefficients: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
) -> torch.Tensor:
    """Evaluate a compact Fourier input at arbitrary continuous solver times."""
    harmonic_count = frequencies.numel()
    if coefficients.shape[-1] != 2 * harmonic_count:
        raise ValueError("Fourier coefficient count does not match frequencies")
    cosine = torch.cos(times.unsqueeze(-1) * frequencies)
    sine = torch.sin(times.unsqueeze(-1) * frequencies)
    a = coefficients[..., :harmonic_count]
    b = coefficients[..., harmonic_count:]
    while a.ndim < cosine.ndim:
        a = a.unsqueeze(-2)
        b = b.unsqueeze(-2)
    return torch.sum(a * cosine + b * sine, dim=-1)


@lru_cache(maxsize=16)
def _gauss_legendre_cpu(order: int) -> tuple[torch.Tensor, torch.Tensor]:
    if order < 2:
        raise ValueError("quadrature order must be at least two")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (
        torch.as_tensor((nodes + 1.0) / 2.0, dtype=torch.float64),
        torch.as_tensor(weights / 2.0, dtype=torch.float64),
    )


def _quadrature(order: int, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nodes, weights = _gauss_legendre_cpu(order)
    return (
        nodes.to(dtype=reference.dtype, device=reference.device),
        weights.to(dtype=reference.dtype, device=reference.device),
    )


def line_integral(
    model: torch.nn.Module,
    start: torch.Tensor,
    end: torch.Tensor,
    *,
    quadrature_order: int = 4,
    node_weight: bool = False,
) -> torch.Tensor:
    """Compute ``integral J(z) dz`` for square or rectangular Jacobians."""
    if start.shape != end.shape:
        raise ValueError("Line-integral endpoints must have matching shapes")
    if start.shape[-1] != int(model.coordinate_dim):
        raise ValueError("Endpoint dimension does not match the Jacobian domain")
    nodes, weights = _quadrature(quadrature_order, start)
    displacement = end - start
    path = start.unsqueeze(-2) + nodes.view(
        *((1,) * (start.ndim - 1)), -1, 1
    ) * displacement.unsqueeze(-2)
    jacobian = model.jacobian(path)
    if jacobian.shape[-2:] != (model.derivative_dim, model.coordinate_dim):
        raise ValueError("Model returned an invalid rectangular Jacobian shape")
    integrand = torch.matmul(jacobian, displacement.unsqueeze(-2).unsqueeze(-1)).squeeze(-1)
    effective_weights = weights * nodes if node_weight else weights
    return torch.sum(
        integrand
        * effective_weights.view(*((1,) * (integrand.ndim - 2)), -1, 1),
        dim=-2,
    )


def native_base_derivative(
    model: torch.nn.Module,
    coordinate_0: torch.Tensor,
    coordinate_1: torch.Tensor,
    state_0: torch.Tensor,
    state_1: torch.Tensor,
    dt: torch.Tensor,
    *,
    quadrature_order: int = 4,
) -> torch.Tensor:
    """Reconstruct the native base derivative without a free offset parameter."""
    if state_0.shape[-1] != model.derivative_dim:
        raise ValueError("Physical displacement must live in derivative space")
    while dt.ndim < state_0.ndim:
        dt = dt.unsqueeze(-1)
    displacement_derivative = (state_1 - state_0) / dt
    correction = line_integral(
        model,
        coordinate_0,
        coordinate_1,
        quadrature_order=quadrature_order,
        node_weight=True,
    )
    return displacement_derivative + correction


def _coordinates(
    state: torch.Tensor,
    time: torch.Tensor,
    coefficients: torch.Tensor | None,
    frequencies: torch.Tensor | None,
) -> torch.Tensor:
    if coefficients is None:
        return state
    if frequencies is None:
        raise ValueError("Frequencies are required for an exogenous Fourier input")
    forcing = evaluate_fourier(coefficients, time, frequencies)
    return torch.cat((state, forcing.unsqueeze(-1)), dim=-1)


def native_rollout(
    model: torch.nn.Module,
    observed_state: torch.Tensor,
    times: torch.Tensor,
    *,
    coefficients: torch.Tensor | None = None,
    frequencies: torch.Tensor | None = None,
    alpha_teacher_forcing: float = 0.0,
    quadrature_order: int = 4,
) -> torch.Tensor:
    """Roll out physical state while evaluating, but never integrating, ``u(t)``.

    The first two physical observations provide the native JacobianODE warm-up.
    Generalized teacher forcing mixes only physical state at observation times.
    """
    if observed_state.shape[-1] != model.derivative_dim:
        raise ValueError("Observed state dimension must equal derivative dimension")
    if observed_state.shape[-2] < 2:
        raise ValueError("Native derivative reconstruction requires two warm-up points")
    if times.shape != observed_state.shape[:-1]:
        raise ValueError("Times must match the trajectory batch and time axes")
    if coefficients is None and model.coordinate_dim != model.derivative_dim:
        raise ValueError("Rectangular rollout requires exogenous coefficients")
    if coefficients is not None and model.coordinate_dim != model.derivative_dim + 1:
        raise ValueError("This experiment supports exactly one exogenous coordinate")

    state_0 = observed_state[..., 0, :]
    state_1 = observed_state[..., 1, :]
    coordinate_0 = _coordinates(
        state_0, times[..., 0], coefficients, frequencies
    )
    coordinate_1 = _coordinates(
        state_1, times[..., 1], coefficients, frequencies
    )
    base_derivative = native_base_derivative(
        model,
        coordinate_0,
        coordinate_1,
        state_0,
        state_1,
        times[..., 1] - times[..., 0],
        quadrature_order=quadrature_order,
    )

    outputs = [state_0, state_1]
    current = state_1

    def derivative(query_time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        coordinate = _coordinates(state, query_time, coefficients, frequencies)
        return base_derivative + line_integral(
            model,
            coordinate_1,
            coordinate,
            quadrature_order=quadrature_order,
        )

    for index in range(1, observed_state.shape[-2] - 1):
        if index > 1 and alpha_teacher_forcing > 0:
            current = (
                (1.0 - alpha_teacher_forcing) * current
                + alpha_teacher_forcing * observed_state[..., index, :]
            )
        time = times[..., index]
        dt = times[..., index + 1] - time
        dt_state = dt.unsqueeze(-1)
        k1 = derivative(time, current)
        k2 = derivative(time + dt / 2, current + dt_state * k1 / 2)
        k3 = derivative(time + dt / 2, current + dt_state * k2 / 2)
        k4 = derivative(time + dt, current + dt_state * k3)
        current = current + dt_state * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        outputs.append(current)
    return torch.stack(outputs, dim=-2)


def loop_closure_residual(
    model: torch.nn.Module,
    points: torch.Tensor,
    *,
    n_loops: int,
    n_loop_points: int,
    quadrature_order: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Construct full-coordinate loops pooled across trials."""
    flat = points.reshape(-1, points.shape[-1])
    indices = torch.randint(
        flat.shape[0],
        (n_loops, n_loop_points),
        generator=generator,
        device=flat.device,
    )
    loops = flat[indices]
    loops = torch.cat((loops, loops[:, :1]), dim=1)
    residual = torch.zeros(
        n_loops, model.derivative_dim, dtype=points.dtype, device=points.device
    )
    for index in range(n_loop_points):
        residual = residual + line_integral(
            model,
            loops[:, index],
            loops[:, index + 1],
            quadrature_order=quadrature_order,
        )
    return residual

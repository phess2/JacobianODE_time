"""Structured rectangular Jacobian models for exogenous additive inputs."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ...models.mlp import MLP


class IntrinsicJacobianNetwork(nn.Module):
    """Learn the square physical-state block ``J_F(x)`` directly."""

    state_dim = 2
    coordinate_dim = 2
    derivative_dim = 2

    def __init__(
        self,
        hidden_dims: Sequence[int] = (256, 1024, 2048, 2048),
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.network = MLP(
            input_dim=self.state_dim,
            hidden_dim=list(hidden_dims),
            num_layers=len(hidden_dims),
            output_dim=self.state_dim * self.state_dim,
            activation=activation,
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state).reshape(*state.shape[:-1], 2, 2)


class AdditiveInputJacobian(nn.Module):
    """Represent ``[J_F(x), g]`` without learning an autonomous ``u`` row."""

    state_dim = 2
    coordinate_dim = 3
    derivative_dim = 2

    def __init__(
        self,
        *,
        input_direction: str,
        hidden_dims: Sequence[int] = (256, 1024, 2048, 2048),
        activation: str = "silu",
        epsilon: float = 1e-8,
        initial_g: Sequence[float] = (0.1, 0.9),
    ) -> None:
        super().__init__()
        if input_direction not in {"oracle", "known", "learned_normalized"}:
            raise ValueError(f"Unknown input-direction mode: {input_direction}")
        self.intrinsic = IntrinsicJacobianNetwork(hidden_dims, activation)
        self.input_direction = input_direction
        self.epsilon = float(epsilon)
        initial = torch.as_tensor(initial_g, dtype=torch.float32)
        if initial.shape != (2,):
            raise ValueError("initial_g must contain two entries")
        if input_direction == "known":
            self.register_buffer("g_fixed", torch.tensor([0.0, 1.0]))
            self.g_raw = None
        else:
            self.g_raw = nn.Parameter(initial.clone())
            self.g_fixed = None

    @property
    def g(self) -> torch.Tensor:
        if self.input_direction == "known":
            return self.g_fixed
        if self.input_direction == "oracle":
            return self.g_raw
        return self.g_raw / (torch.linalg.vector_norm(self.g_raw) + self.epsilon)

    def jacobian(self, coordinates: torch.Tensor) -> torch.Tensor:
        if coordinates.shape[-1] != self.coordinate_dim:
            raise ValueError("Additive-input coordinates must have shape (..., 3)")
        state_block = self.intrinsic(coordinates[..., :2])
        input_column = self.g.to(
            dtype=coordinates.dtype, device=coordinates.device
        ).expand(*coordinates.shape[:-1], 2).unsqueeze(-1)
        return torch.cat((state_block, input_column), dim=-1)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.jacobian(coordinates).flatten(-2)


class AutonomousJacobian(nn.Module):
    """Misspecified autonomous negative control on physical state only."""

    state_dim = 2
    coordinate_dim = 2
    derivative_dim = 2

    def __init__(
        self,
        *,
        hidden_dims: Sequence[int] = (256, 1024, 2048, 2048),
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.intrinsic = IntrinsicJacobianNetwork(hidden_dims, activation)

    def jacobian(self, coordinates: torch.Tensor) -> torch.Tensor:
        if coordinates.shape[-1] != 2:
            raise ValueError("Autonomous coordinates must have shape (..., 2)")
        return self.intrinsic(coordinates)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.jacobian(coordinates).flatten(-2)

"""Alternating optimization for exogenous hidden-input JacobianODE."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from ..teacher_forcing import get_alpha_lyap
from .dynamics import (
    evaluate_fourier,
    loop_closure_residual,
    native_rollout,
)


@dataclass
class TrainingResult:
    """Validation-selected model and latent state."""

    model_state: dict[str, torch.Tensor]
    training_coefficients: torch.Tensor | None = None
    validation_coefficients: torch.Tensor | None = None
    history: list[dict[str, float]] = field(default_factory=list)
    best_round: int = -1
    best_validation_loss: float = float("inf")


def _set_requires_grad(module: nn.Module, value: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(value)


class WindowSampler:
    """Deterministic random sampling of multi-step trajectory windows."""

    def __init__(
        self,
        states: torch.Tensor,
        times: torch.Tensor,
        *,
        sequence_length: int,
        seed: int,
        max_time_index: int | None = None,
    ) -> None:
        if sequence_length < 3:
            raise ValueError("sequence_length must include two warm-up and one predicted point")
        self.states = states
        self.times = times
        self.sequence_length = int(sequence_length)
        self.max_time_index = (
            states.shape[1] if max_time_index is None else int(max_time_index)
        )
        if self.max_time_index < self.sequence_length:
            raise ValueError("Requested time range is shorter than one window")
        self.generator = torch.Generator(device=states.device)
        self.generator.manual_seed(int(seed))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        trajectory_ids = torch.randint(
            self.states.shape[0],
            (batch_size,),
            generator=self.generator,
            device=self.states.device,
        )
        starts = torch.randint(
            self.max_time_index - self.sequence_length + 1,
            (batch_size,),
            generator=self.generator,
            device=self.states.device,
        )
        offsets = torch.arange(self.sequence_length, device=self.states.device)
        indices = starts[:, None] + offsets[None, :]
        return (
            trajectory_ids,
            self.states[trajectory_ids[:, None], indices],
            self.times[indices],
        )


def _trajectory_loss(
    model: nn.Module,
    state_window: torch.Tensor,
    time_window: torch.Tensor,
    frequencies: torch.Tensor,
    coefficients: torch.Tensor | None,
    *,
    alpha: float,
    quadrature_order: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    predicted = native_rollout(
        model,
        state_window,
        time_window,
        coefficients=coefficients,
        frequencies=frequencies if coefficients is not None else None,
        alpha_teacher_forcing=alpha,
        quadrature_order=quadrature_order,
    )
    loss = torch.mean((predicted[..., 2:, :] - state_window[..., 2:, :]) ** 2)
    return loss, predicted


def initialize_coefficients(
    trajectory_count: int,
    coefficient_count: int,
    *,
    standard_deviation: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Parameter:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    values = torch.randn(
        trajectory_count,
        coefficient_count,
        generator=generator,
        device=device,
        dtype=dtype,
    ) * float(standard_deviation)
    return nn.Parameter(values)


def infer_latent_coefficients(
    model: nn.Module,
    states: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
    config: Mapping[str, Any],
    *,
    seed: int,
    steps: int,
    initial: torch.Tensor | None = None,
    max_time_index: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Freeze the Jacobian and optimize only per-trajectory Fourier coefficients."""
    previous_flags = [parameter.requires_grad for parameter in model.parameters()]
    _set_requires_grad(model, False)
    if initial is None:
        coefficients = initialize_coefficients(
            states.shape[0],
            2 * frequencies.numel(),
            standard_deviation=float(config["coefficient_init_std"]),
            seed=seed,
            device=states.device,
            dtype=states.dtype,
        )
    else:
        coefficients = nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.Adam(
        [coefficients], lr=float(config["latent_learning_rate"])
    )
    sampler = WindowSampler(
        states,
        times,
        sequence_length=int(config["sequence_length"]),
        seed=seed + 17,
        max_time_index=max_time_index,
    )
    final_trajectory_loss = float("nan")
    for _ in range(int(steps)):
        trajectory_ids, state_window, time_window = sampler.sample(
            int(config["batch_size"])
        )
        optimizer.zero_grad(set_to_none=True)
        trajectory_loss, _ = _trajectory_loss(
            model,
            state_window,
            time_window,
            frequencies,
            coefficients[trajectory_ids],
            alpha=float(config.get("inference_teacher_forcing", 0.0)),
            quadrature_order=int(config["quadrature_order"]),
        )
        penalty = float(config["coefficient_l2"]) * torch.mean(coefficients**2)
        loss = trajectory_loss + penalty
        loss.backward()
        torch.nn.utils.clip_grad_norm_([coefficients], float(config["gradient_clip"]))
        optimizer.step()
        final_trajectory_loss = float(trajectory_loss.detach())

    for parameter, flag in zip(model.parameters(), previous_flags, strict=True):
        parameter.requires_grad_(flag)
    metrics = {
        "latent_trajectory_loss": final_trajectory_loss,
        "coefficient_norm_mean": float(
            torch.linalg.vector_norm(coefficients.detach(), dim=-1).mean()
        ),
        "coefficient_norm_std": float(
            torch.linalg.vector_norm(coefficients.detach(), dim=-1).std()
        ),
    }
    return coefficients.detach(), metrics


def _coordinates_for_loop(
    state: torch.Tensor,
    times: torch.Tensor,
    coefficients: torch.Tensor | None,
    frequencies: torch.Tensor,
) -> torch.Tensor:
    if coefficients is None:
        return state
    forcing = evaluate_fourier(coefficients, times, frequencies)
    return torch.cat((state, forcing.unsqueeze(-1)), dim=-1)


def train_jacobian_phase(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    states: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
    config: Mapping[str, Any],
    *,
    coefficients: torch.Tensor | None,
    steps: int,
    seed: int,
    alpha: float,
) -> tuple[dict[str, float], float]:
    """Freeze latent coefficients and train the rectangular Jacobian model."""
    _set_requires_grad(model, True)
    coefficients = None if coefficients is None else coefficients.detach()
    sampler = WindowSampler(
        states,
        times,
        sequence_length=int(config["sequence_length"]),
        seed=seed,
    )
    loop_generator = torch.Generator(device=states.device)
    loop_generator.manual_seed(seed + 29)
    last_metrics: dict[str, float] = {}
    for step in range(int(steps)):
        trajectory_ids, state_window, time_window = sampler.sample(
            int(config["batch_size"])
        )
        batch_coefficients = (
            None if coefficients is None else coefficients[trajectory_ids]
        )
        optimizer.zero_grad(set_to_none=True)
        trajectory_loss, _ = _trajectory_loss(
            model,
            state_window,
            time_window,
            frequencies,
            batch_coefficients,
            alpha=alpha,
            quadrature_order=int(config["quadrature_order"]),
        )
        points = _coordinates_for_loop(
            state_window, time_window, batch_coefficients, frequencies
        )
        loop_residual = loop_closure_residual(
            model,
            points,
            n_loops=int(config["n_loops"]),
            n_loop_points=int(config["n_loop_points"]),
            quadrature_order=int(config["quadrature_order"]),
            generator=loop_generator,
        )
        loop_loss = torch.mean(loop_residual**2)
        loss = trajectory_loss + float(config["loop_closure_weight"]) * loop_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        optimizer.step()

        if bool(config.get("teacher_forcing_annealing", True)) and (
            step + 1
        ) % int(config.get("teacher_forcing_update_interval", 5)) == 0:
            with torch.no_grad():
                jacobian = model.jacobian(points)
                state_block = jacobian[..., :2, :2]
                target_alpha = get_alpha_lyap(
                    torch.linalg.matrix_exp(
                        state_block * float(times[1] - times[0])
                    )
                )
                target_alpha = float(target_alpha)
                gamma = float(config.get("teacher_forcing_gamma", 0.999))
                alpha = max(
                    float(config.get("min_teacher_forcing", 0.0)),
                    gamma * alpha + (1.0 - gamma) * target_alpha,
                )
                if bool(config.get("use_scheduler", True)):
                    minimum_alpha = float(config.get("min_teacher_forcing", 0.0))
                    normalized_alpha = (alpha - minimum_alpha) / (1.0 - minimum_alpha)
                    k_scale = float(config.get("scheduler_k_scale", 1.0))
                    scale = normalized_alpha / (
                        normalized_alpha
                        + (1.0 - normalized_alpha)
                        * math.exp(-k_scale * normalized_alpha)
                    )
                    learning_rate = float(config.get("minimum_learning_rate", 1e-6)) + scale * (
                        float(config["jacobian_learning_rate"])
                        - float(config.get("minimum_learning_rate", 1e-6))
                    )
                    for parameter_group in optimizer.param_groups:
                        parameter_group["lr"] = learning_rate
        last_metrics = {
            "jacobian_phase_trajectory_loss": float(trajectory_loss.detach()),
            "loop_closure_loss": float(loop_loss.detach()),
            "alpha_teacher_forcing": float(alpha),
            "jacobian_learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
    return last_metrics, alpha


@torch.no_grad()
def validation_trajectory_loss(
    model: nn.Module,
    states: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
    config: Mapping[str, Any],
    *,
    coefficients: torch.Tensor | None,
    seed: int,
) -> float:
    sampler = WindowSampler(
        states,
        times,
        sequence_length=int(config["sequence_length"]),
        seed=seed,
    )
    losses = []
    for _ in range(int(config["validation_batches"])):
        trajectory_ids, state_window, time_window = sampler.sample(
            int(config["batch_size"])
        )
        loss, _ = _trajectory_loss(
            model,
            state_window,
            time_window,
            frequencies,
            None if coefficients is None else coefficients[trajectory_ids],
            alpha=0.0,
            quadrature_order=int(config["quadrature_order"]),
        )
        losses.append(loss)
    return float(torch.stack(losses).mean())


def alternating_train(
    model: nn.Module,
    train_states: torch.Tensor,
    validation_states: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
    config: Mapping[str, Any],
    *,
    condition: str,
    model_seed: int,
    oracle_train_coefficients: torch.Tensor | None = None,
    oracle_validation_coefficients: torch.Tensor | None = None,
    log_callback: Any | None = None,
) -> TrainingResult:
    """Run validation-selected alternating optimization without test access."""
    hidden = condition in {"hidden_known_direction", "hidden_unknown_direction"}
    oracle = condition == "oracle"
    if oracle:
        if oracle_train_coefficients is None or oracle_validation_coefficients is None:
            raise ValueError("Oracle training requires exact clean input coefficients")
    elif oracle_train_coefficients is not None or oracle_validation_coefficients is not None:
        raise AssertionError("Hidden-input/autonomous training must not receive true coefficients")

    train_coefficients = None
    validation_coefficients = None
    if hidden:
        train_coefficients = initialize_coefficients(
            train_states.shape[0],
            2 * frequencies.numel(),
            standard_deviation=float(config["coefficient_init_std"]),
            seed=model_seed + 1_000,
            device=train_states.device,
            dtype=train_states.dtype,
        ).detach()
        validation_coefficients = initialize_coefficients(
            validation_states.shape[0],
            2 * frequencies.numel(),
            standard_deviation=float(config["coefficient_init_std"]),
            seed=model_seed + 2_000,
            device=train_states.device,
            dtype=train_states.dtype,
        ).detach()
    elif oracle:
        train_coefficients = oracle_train_coefficients.detach()
        validation_coefficients = oracle_validation_coefficients.detach()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["jacobian_learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    result = TrainingResult(model_state=copy.deepcopy(model.state_dict()))
    alpha = float(config.get("initial_teacher_forcing", 1.0))
    stagnant_rounds = 0
    previous_best = float("inf")

    for outer_round in range(int(config["outer_rounds"])):
        round_metrics: dict[str, float] = {"outer_round": float(outer_round)}
        if hidden:
            train_coefficients, latent_metrics = infer_latent_coefficients(
                model,
                train_states,
                times,
                frequencies,
                config,
                seed=model_seed + 10_000 + outer_round,
                steps=int(config["latent_steps_per_round"]),
                initial=train_coefficients,
            )
            round_metrics.update(latent_metrics)
        jacobian_metrics, alpha = train_jacobian_phase(
            model,
            optimizer,
            train_states,
            times,
            frequencies,
            config,
            coefficients=train_coefficients,
            steps=int(config["jacobian_epochs_per_round"])
            * int(config["jacobian_steps_per_epoch"]),
            seed=model_seed + 20_000 + outer_round,
            alpha=alpha,
        )
        round_metrics.update(jacobian_metrics)

        if hidden:
            validation_coefficients, validation_latent_metrics = infer_latent_coefficients(
                model,
                validation_states,
                times,
                frequencies,
                config,
                seed=model_seed + 30_000 + outer_round,
                steps=int(config["validation_latent_steps_per_round"]),
                initial=validation_coefficients,
            )
            round_metrics.update(
                {f"validation_{key}": value for key, value in validation_latent_metrics.items()}
            )
        validation_loss = validation_trajectory_loss(
            model,
            validation_states,
            times,
            frequencies,
            config,
            coefficients=validation_coefficients,
            seed=model_seed + 40_000,
        )
        round_metrics["validation_trajectory_loss"] = validation_loss
        if hasattr(model, "g"):
            direction = model.g.detach()
            round_metrics["g_0"] = float(direction[0])
            round_metrics["g_1"] = float(direction[1])
            round_metrics["g_norm"] = float(torch.linalg.vector_norm(direction))

        if validation_loss < result.best_validation_loss:
            result.best_validation_loss = validation_loss
            result.best_round = outer_round
            result.model_state = copy.deepcopy(model.state_dict())
            result.training_coefficients = (
                None if train_coefficients is None else train_coefficients.detach().cpu().clone()
            )
            result.validation_coefficients = (
                None
                if validation_coefficients is None
                else validation_coefficients.detach().cpu().clone()
            )

        improvement = (
            (previous_best - validation_loss) / previous_best
            if np.isfinite(previous_best) and validation_loss < previous_best
            else 0.0
        )
        if validation_loss < previous_best:
            previous_best = validation_loss
        if outer_round + 1 >= int(config.get("minimum_outer_rounds", 1)):
            stagnant_rounds = (
                stagnant_rounds + 1
                if improvement < float(config["outer_improvement_threshold"])
                else 0
            )
        round_metrics["validation_relative_improvement"] = float(improvement)
        result.history.append(round_metrics)
        if log_callback is not None:
            log_callback(round_metrics, step=outer_round)
        if stagnant_rounds >= int(config["outer_patience"]):
            break

    model.load_state_dict(result.model_state)
    return result

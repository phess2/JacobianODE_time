"""Held-out evaluation and global scale/sign alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from .dynamics import evaluate_fourier, loop_closure_residual, native_rollout
from .training import WindowSampler, infer_latent_coefficients


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, Any]
    arrays: dict[str, np.ndarray]
    inferred_coefficients: np.ndarray | None
    half_inferred_coefficients: np.ndarray | None


def _mse(true: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean((np.asarray(true) - np.asarray(predicted)) ** 2))


def _rmse(true: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(_mse(true, predicted)))


def _r2(true: np.ndarray, predicted: np.ndarray) -> float:
    true = np.asarray(true)
    predicted = np.asarray(predicted)
    denominator = float(np.sum((true - np.mean(true)) ** 2))
    if denominator == 0:
        return float("nan")
    return float(1.0 - np.sum((true - predicted) ** 2) / denominator)


def _correlation(true: np.ndarray, predicted: np.ndarray) -> float:
    true = np.asarray(true).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    if np.std(true) == 0 or np.std(predicted) == 0:
        return float("nan")
    return float(np.corrcoef(true, predicted)[0, 1])


def global_scale_alignment(
    inferred: np.ndarray, true: np.ndarray
) -> tuple[float, np.ndarray]:
    """Fit exactly one scalar jointly over every test trial and time point."""
    inferred = np.asarray(inferred)
    true = np.asarray(true)
    denominator = float(np.sum(inferred**2))
    if denominator <= np.finfo(float).tiny:
        return 0.0, np.zeros_like(inferred)
    scale = float(np.sum(inferred * true) / denominator)
    return scale, scale * inferred


def _jacobian_metrics(
    predicted_state_block: np.ndarray,
    predicted_input_column: np.ndarray | None,
) -> dict[str, Any]:
    target_state = np.asarray([[0.0, 1.0], [-1.0, -0.2]])
    target_state_samples = np.broadcast_to(target_state, predicted_state_block.shape)
    difference = predicted_state_block - target_state_samples
    component_errors = {
        f"j_x_{row}_{column}_error_mean": float(np.mean(difference[..., row, column]))
        for row in range(2)
        for column in range(2)
    }
    component_errors.update(
        {
            f"j_x_{row}_{column}_rmse": float(
                np.sqrt(np.mean(difference[..., row, column] ** 2))
            )
            for row in range(2)
            for column in range(2)
        }
    )
    frobenius_per_point = np.linalg.norm(difference, axis=(-2, -1))
    target_norm = float(np.linalg.norm(target_state))
    metrics: dict[str, Any] = {
        "state_jacobian_mse": _mse(target_state_samples, predicted_state_block),
        "state_jacobian_frobenius_error": float(np.mean(frobenius_per_point)),
        "state_jacobian_normalized_frobenius": float(
            np.mean(frobenius_per_point) / target_norm
        ),
        "state_jacobian_r2": _r2(target_state_samples, predicted_state_block),
        "state_jacobian_mean": np.mean(predicted_state_block, axis=tuple(range(predicted_state_block.ndim - 2))).tolist(),
        "state_jacobian_component_variance": np.var(
            predicted_state_block, axis=tuple(range(predicted_state_block.ndim - 2))
        ).tolist(),
        "state_jacobian_component_rms_variation": np.sqrt(
            np.mean(
                (
                    predicted_state_block
                    - np.mean(
                        predicted_state_block,
                        axis=tuple(range(predicted_state_block.ndim - 2)),
                        keepdims=True,
                    )
                )
                ** 2,
                axis=tuple(range(predicted_state_block.ndim - 2)),
            )
        ).tolist(),
    }
    metrics.update(component_errors)
    if predicted_input_column is not None:
        target_full = np.asarray([[0.0, 1.0, 0.0], [-1.0, -0.2, 0.3]])
        predicted_full = np.concatenate(
            (
                predicted_state_block,
                np.broadcast_to(
                    predicted_input_column,
                    (*predicted_state_block.shape[:-2], 2),
                )[..., None],
            ),
            axis=-1,
        )
        target_full_samples = np.broadcast_to(target_full, predicted_full.shape)
        full_difference = predicted_full - target_full_samples
        metrics.update(
            {
                "full_jacobian_mse": _mse(target_full_samples, predicted_full),
                "full_jacobian_frobenius_error": float(
                    np.mean(np.linalg.norm(full_difference, axis=(-2, -1)))
                ),
                "full_jacobian_normalized_frobenius": float(
                    np.mean(np.linalg.norm(full_difference, axis=(-2, -1)))
                    / np.linalg.norm(target_full)
                ),
                "full_jacobian_r2": _r2(target_full_samples, predicted_full),
                "full_jacobian_mean": np.mean(
                    predicted_full, axis=tuple(range(predicted_full.ndim - 2))
                ).tolist(),
                "full_jacobian_component_variance": np.var(
                    predicted_full, axis=tuple(range(predicted_full.ndim - 2))
                ).tolist(),
            }
        )
    return metrics


@torch.no_grad()
def _ten_step_metrics(
    model: torch.nn.Module,
    observed_states: torch.Tensor,
    clean_states: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
    coefficients: torch.Tensor | None,
    config: Mapping[str, Any],
    seed: int,
) -> tuple[float, float]:
    sampler_observed = WindowSampler(
        observed_states,
        times,
        sequence_length=int(config["sequence_length"]),
        seed=seed,
    )
    squared_errors = []
    true_values = []
    predicted_values = []
    for _ in range(int(config["evaluation_batches"])):
        trajectory_ids, observed_window, time_window = sampler_observed.sample(
            int(config["batch_size"])
        )
        offsets = torch.arange(int(config["sequence_length"]), device=times.device)
        # Recover starts from the sampled time grid, whose spacing is uniform.
        starts = torch.round(time_window[:, 0] / (times[1] - times[0])).long()
        indices = starts[:, None] + offsets[None]
        clean_window = clean_states[trajectory_ids[:, None], indices]
        prediction = native_rollout(
            model,
            observed_window,
            time_window,
            coefficients=None if coefficients is None else coefficients[trajectory_ids],
            frequencies=frequencies if coefficients is not None else None,
            alpha_teacher_forcing=0.0,
            quadrature_order=int(config["quadrature_order"]),
        )
        target = clean_window[:, 2:]
        predicted = prediction[:, 2:]
        squared_errors.append((target - predicted).pow(2).reshape(-1))
        true_values.append(target.reshape(-1))
        predicted_values.append(predicted.reshape(-1))
    true = torch.cat(true_values).cpu().numpy()
    predicted = torch.cat(predicted_values).cpu().numpy()
    return float(torch.cat(squared_errors).mean()), _r2(true, predicted)


def evaluate_test_condition(
    model: torch.nn.Module,
    observed_states: torch.Tensor,
    clean_states: torch.Tensor,
    true_inputs: np.ndarray,
    true_coefficients: torch.Tensor,
    times: torch.Tensor,
    frequencies: torch.Tensor,
    config: Mapping[str, Any],
    *,
    condition: str,
    model_seed: int,
) -> EvaluationResult:
    """Freeze the selected model, infer new test drives, then open sealed truth."""
    hidden = condition in {"hidden_known_direction", "hidden_unknown_direction"}
    oracle = condition == "oracle"
    inferred_coefficients = None
    half_coefficients = None
    inference_metrics: dict[str, float] = {}
    if hidden:
        inferred_coefficients, inference_metrics = infer_latent_coefficients(
            model,
            observed_states,
            times,
            frequencies,
            config,
            seed=model_seed + 50_000,
            steps=int(config["test_latent_steps"]),
        )
        rollout_coefficients = inferred_coefficients
    elif oracle:
        rollout_coefficients = true_coefficients
    else:
        rollout_coefficients = None

    ten_step_mse, ten_step_r2 = _ten_step_metrics(
        model,
        observed_states,
        clean_states,
        times,
        frequencies,
        rollout_coefficients,
        config,
        model_seed + 51_000,
    )
    with torch.no_grad():
        full_rollout = native_rollout(
            model,
            observed_states,
            times.expand(observed_states.shape[0], -1),
            coefficients=rollout_coefficients,
            frequencies=frequencies if rollout_coefficients is not None else None,
            alpha_teacher_forcing=0.0,
            quadrature_order=int(config["quadrature_order"]),
        )
    full_prediction = full_rollout.cpu().numpy()
    clean_numpy = clean_states.cpu().numpy()
    metrics: dict[str, Any] = {
        "ten_step_trajectory_mse": ten_step_mse,
        "ten_step_trajectory_r2": ten_step_r2,
        "long_free_run_mse": _mse(clean_numpy[:, 2:], full_prediction[:, 2:]),
        "long_free_run_r2": _r2(clean_numpy[:, 2:], full_prediction[:, 2:]),
        **inference_metrics,
    }

    inferred_inputs = None
    aligned_inputs = None
    alignment_scale = None
    aligned_g = None
    if hidden:
        with torch.no_grad():
            inferred_inputs = evaluate_fourier(
                inferred_coefficients,
                times.expand(observed_states.shape[0], -1),
                frequencies,
            ).cpu().numpy()
        alignment_scale, aligned_inputs = global_scale_alignment(
            inferred_inputs, true_inputs
        )
        metrics.update(
            {
                "input_global_alignment_scale": alignment_scale,
                "input_r2": _r2(true_inputs, aligned_inputs),
                "input_pearson": _correlation(true_inputs, aligned_inputs),
                "input_rmse": _rmse(true_inputs, aligned_inputs),
            }
        )

    evaluation_coordinates = torch.cat(
        (
            clean_states,
            torch.as_tensor(
                true_inputs, dtype=clean_states.dtype, device=clean_states.device
            ).unsqueeze(-1),
        ),
        dim=-1,
    )
    with torch.no_grad():
        if condition == "autonomous":
            predicted_jacobian = model.jacobian(clean_states).cpu().numpy()
        else:
            predicted_jacobian = model.jacobian(evaluation_coordinates).cpu().numpy()
    predicted_state_block = predicted_jacobian[..., :2, :2]
    predicted_input_column = None
    if condition != "autonomous":
        raw_g = model.g.detach().cpu().numpy()
        if hidden:
            aligned_g = raw_g / alignment_scale if alignment_scale != 0 else raw_g * np.nan
        else:
            aligned_g = raw_g
        true_g = np.asarray([0.0, 0.3])
        cosine = float(
            np.dot(aligned_g, true_g)
            / (np.linalg.norm(aligned_g) * np.linalg.norm(true_g))
        )
        metrics.update(
            {
                "input_direction_cosine": cosine,
                "input_direction_raw": raw_g.tolist(),
                "input_direction_aligned": aligned_g.tolist(),
            }
        )
        if oracle:
            metrics["input_direction_magnitude_error"] = float(
                abs(np.linalg.norm(raw_g) - np.linalg.norm(true_g))
            )
        predicted_input_column = aligned_g
    metrics.update(_jacobian_metrics(predicted_state_block, predicted_input_column))

    if hidden:
        half_index = observed_states.shape[1] // 2
        half_coefficients, _ = infer_latent_coefficients(
            model,
            observed_states,
            times,
            frequencies,
            config,
            seed=model_seed + 60_000,
            steps=int(config["half_test_latent_steps"]),
            max_time_index=half_index,
        )
        with torch.no_grad():
            half_inputs = evaluate_fourier(
                half_coefficients,
                times.expand(observed_states.shape[0], -1),
                frequencies,
            ).cpu().numpy()
            half_rollout = native_rollout(
                model,
                observed_states,
                times.expand(observed_states.shape[0], -1),
                coefficients=half_coefficients,
                frequencies=frequencies,
                alpha_teacher_forcing=0.0,
                quadrature_order=int(config["quadrature_order"]),
            ).cpu().numpy()
        half_scale, _ = global_scale_alignment(
            half_inputs[:, :half_index], true_inputs[:, :half_index]
        )
        aligned_half_inputs = half_scale * half_inputs
        metrics.update(
            {
                "future_input_alignment_scale": half_scale,
                "future_input_first_half_r2": _r2(
                    true_inputs[:, :half_index], aligned_half_inputs[:, :half_index]
                ),
                "future_input_second_half_r2": _r2(
                    true_inputs[:, half_index:], aligned_half_inputs[:, half_index:]
                ),
                "future_input_second_half_rmse": _rmse(
                    true_inputs[:, half_index:], aligned_half_inputs[:, half_index:]
                ),
                "future_state_second_half_mse": _mse(
                    clean_numpy[:, half_index:], half_rollout[:, half_index:]
                ),
                "future_state_second_half_r2": _r2(
                    clean_numpy[:, half_index:], half_rollout[:, half_index:]
                ),
            }
        )
    else:
        half_inputs = None
        aligned_half_inputs = None
        half_rollout = None

    with torch.no_grad():
        loop_coefficients = rollout_coefficients
        if loop_coefficients is None:
            loop_points = observed_states
        else:
            loop_u = evaluate_fourier(
                loop_coefficients,
                times.expand(observed_states.shape[0], -1),
                frequencies,
            )
            loop_points = torch.cat((observed_states, loop_u.unsqueeze(-1)), dim=-1)
        generator = torch.Generator(device=observed_states.device)
        generator.manual_seed(model_seed + 70_000)
        residual = loop_closure_residual(
            model,
            loop_points,
            n_loops=int(config["evaluation_loops"]),
            n_loop_points=int(config["n_loop_points"]),
            quadrature_order=int(config["quadrature_order"]),
            generator=generator,
        )
        metrics["test_loop_closure_mse"] = float(torch.mean(residual**2))
        metrics["test_loop_closure_rms"] = float(torch.sqrt(torch.mean(residual**2)))

    arrays = {
        "times": times.cpu().numpy(),
        "true_states": clean_numpy,
        "observed_states": observed_states.cpu().numpy(),
        "predicted_states": full_prediction,
        "true_inputs": np.asarray(true_inputs),
        "predicted_jacobians": predicted_jacobian,
    }
    if inferred_inputs is not None:
        arrays["inferred_inputs"] = inferred_inputs
        arrays["aligned_inferred_inputs"] = aligned_inputs
    if aligned_g is not None:
        arrays["aligned_input_direction"] = np.asarray(aligned_g)
    if half_inputs is not None:
        arrays["half_inferred_inputs"] = half_inputs
        arrays["half_aligned_inferred_inputs"] = aligned_half_inputs
        arrays["half_predicted_states"] = half_rollout
    return EvaluationResult(
        metrics,
        arrays,
        None if inferred_coefficients is None else inferred_coefficients.cpu().numpy(),
        None if half_coefficients is None else half_coefficients.cpu().numpy(),
    )

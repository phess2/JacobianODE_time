"""Preflight the sealed dataset and rectangular analytic contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from JacobianODE.jacobians.hidden_input.data import (
    DEFAULT_FREQUENCIES,
    generate_hidden_input_dataset,
)
from JacobianODE.jacobians.hidden_input.dynamics import (
    line_integral,
    loop_closure_residual,
)

REPOSITORY = Path(__file__).resolve().parents[1]
OUTPUT = REPOSITORY / "outputs/hidden_input/linear/preflight/preflight.json"


class AnalyticJacobian(nn.Module):
    coordinate_dim = 3
    derivative_dim = 2

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "matrix",
            torch.tensor([[0.0, 1.0, 0.0], [-1.0, -0.2, 0.3]], dtype=torch.float64),
        )

    def jacobian(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.matrix.expand(*coordinates.shape[:-1], 2, 3)


def main() -> None:
    config = {
        "system": "linear",
        "data_seed": 1729,
        "frequencies": DEFAULT_FREQUENCIES.tolist(),
        "coefficient_std": 0.5,
        "drives_per_anchor": 8,
        "duration": float(8 * np.pi),
        "points_per_period": 100,
        "solver": "DOP853",
        "rtol": 1e-10,
        "atol": 1e-12,
        "input_gain": 0.3,
        "observation_noise": 0.0,
    }
    dataset = generate_hidden_input_dataset(
        config, REPOSITORY / "outputs/hidden_input/linear/data_cache"
    )
    expected_counts = {"train": 256, "val": 64, "test": 64}
    checks: dict[str, object] = {}
    for split, count in expected_counts.items():
        states = dataset.observed.states[split]
        coefficients = dataset.sealed.coefficients[split]
        inputs = dataset.sealed.inputs[split]
        assert states.shape == (count, 401, 2)
        assert coefficients.shape == (count, 8)
        assert inputs.shape == (count, 401)
        assert np.allclose(
            dataset.sealed.clean_states[split][:, 0],
            np.repeat(dataset.sealed.anchors[split], 8, axis=0),
        )
        checks[f"{split}_shape"] = list(states.shape)
        checks[f"{split}_coefficient_std"] = float(np.std(coefficients))
    train_anchors = dataset.sealed.anchors["train"]
    validation_anchors = dataset.sealed.anchors["val"]
    test_anchors = dataset.sealed.anchors["test"]
    all_anchors = np.concatenate((train_anchors, validation_anchors, test_anchors))
    assert np.unique(all_anchors, axis=0).shape[0] == 48
    assert np.min(all_anchors) >= -2 and np.max(all_anchors) <= 2
    assert dataset.observed.states["train"].shape[-1] == 2
    assert (dataset.cache_dir / "observed.npz").exists()
    assert (dataset.cache_dir / "sealed_ground_truth.npz").exists()

    model = AnalyticJacobian()
    generator = torch.Generator().manual_seed(1729)
    start = torch.randn(32, 3, generator=generator, dtype=torch.float64)
    end = torch.randn(32, 3, generator=generator, dtype=torch.float64)
    integral = line_integral(model, start, end, quadrature_order=4)
    expected = torch.matmul(model.matrix, (end - start).unsqueeze(-1)).squeeze(-1)
    line_error = float(torch.max(torch.abs(integral - expected)))
    loop_error = float(
        torch.max(
            torch.abs(
                loop_closure_residual(
                    model,
                    torch.randn(8, 20, 3, generator=generator, dtype=torch.float64),
                    n_loops=32,
                    n_loop_points=8,
                    quadrature_order=4,
                    generator=generator,
                )
            )
        )
    )
    assert line_error < 1e-12
    assert loop_error < 1e-11
    checks.update(
        {
            "data_seed": 1729,
            "time_count": int(dataset.observed.times.size),
            "dt": float(dataset.observed.times[1] - dataset.observed.times[0]),
            "duration": float(dataset.observed.times[-1]),
            "anchor_min": np.min(all_anchors, axis=0).tolist(),
            "anchor_max": np.max(all_anchors, axis=0).tolist(),
            "unique_anchor_count": int(np.unique(all_anchors, axis=0).shape[0]),
            "analytic_line_integral_max_error": line_error,
            "analytic_loop_max_residual": loop_error,
            "observed_file": str(dataset.cache_dir / "observed.npz"),
            "sealed_truth_file": str(dataset.cache_dir / "sealed_ground_truth.npz"),
            "observed_coordinate_count": 2,
            "latent_coefficient_count": 8,
            "predicted_derivative_count": 2,
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()

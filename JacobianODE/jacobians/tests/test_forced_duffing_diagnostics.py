"""Tests for the forced-Duffing diagnostic export helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ..forced_duffing_diagnostics import (
    compute_component_diagnostics,
    discover_final_checkpoints,
    fit_j23_harmonic,
    validate_export_manifest,
    wrap_phase,
)


def test_wrap_phase_uses_half_open_interval():
    values = wrap_phase(np.array([-3.0 * np.pi, -np.pi, 0.0, np.pi, 3.0 * np.pi]))
    np.testing.assert_allclose(values, [-np.pi, -np.pi, 0.0, -np.pi, -np.pi])


@pytest.mark.parametrize(
    ("scale", "shift", "offset"),
    [(1.0, 0.0, 0.0), (0.4, np.pi / 5.0, 0.12), (1.8, -np.pi / 4.0, -0.2)],
)
def test_harmonic_fit_recovers_scale_phase_and_offset(scale, shift, offset):
    phase = np.linspace(0.0, 8.0 * np.pi, 1000, endpoint=False)
    amplitude = 0.36
    prediction = -scale * amplitude * np.sin(phase + shift) + offset
    fit = fit_j23_harmonic(phase, prediction, true_amplitude=amplitude)

    assert fit["amplitude_ratio"] == pytest.approx(scale, abs=1e-10)
    assert fit["phase_error_radians"] == pytest.approx(shift, abs=1e-10)
    assert fit["dc_offset"] == pytest.approx(offset, abs=1e-10)
    assert fit["harmonic_r2"] == pytest.approx(1.0)
    assert fit["residual_rms"] == pytest.approx(0.0, abs=1e-10)


def test_component_diagnostics_recover_analytic_jacobian():
    q = np.linspace(-1.5, 1.5, 400)
    time = np.linspace(0.0, 20.0, 400)
    states = np.column_stack((q, np.zeros_like(q), time))
    truth = np.zeros((400, 3, 3))
    truth[:, 0, 1] = 1.0
    truth[:, 1, 0] = 1.0 - 3.0 * q**2
    truth[:, 1, 1] = -0.2
    truth[:, 1, 2] = -0.36 * np.sin(1.2 * time)

    diagnostics = compute_component_diagnostics(
        states, truth, truth, omega=1.2, gamma=0.3
    )
    assert diagnostics["j21"]["slope"] == pytest.approx(-3.0)
    assert diagnostics["j21"]["intercept"] == pytest.approx(1.0)
    assert diagnostics["j21"]["rmse"] == pytest.approx(0.0)
    assert diagnostics["j22"]["bias"] == pytest.approx(0.0)
    assert diagnostics["j22"]["std"] == pytest.approx(0.0)
    assert diagnostics["j23"]["amplitude_ratio"] == pytest.approx(1.0)
    assert diagnostics["j23"]["phase_error_radians"] == pytest.approx(0.0)


def test_checkpoint_discovery_requires_exact_complete_matrix(tmp_path):
    for noise in (0.01, 0.05, 0.1):
        for run_number in range(5):
            checkpoint = (
                tmp_path
                / f"noise_{noise}"
                / f"seed_{run_number}"
                / "artifacts/JacobianODE-nonautonomous-duffing/run/checkpoints/epoch=1-step=2.ckpt"
            )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.touch()

    discovered = discover_final_checkpoints(tmp_path)
    assert len(discovered) == 15
    duplicate = next(iter(discovered.values())).with_name("epoch=2-step=3.ckpt")
    duplicate.touch()
    with pytest.raises(RuntimeError, match="Expected one"):
        discover_final_checkpoints(tmp_path)


def test_checkpoint_discovery_supports_an_isolated_project_namespace(tmp_path):
    project = "JacobianODE-nonautonomous-duffing-paper-match"
    for noise in (0.01, 0.05, 0.1):
        for run_number in range(5):
            checkpoint = (
                tmp_path
                / f"noise_{noise}"
                / f"seed_{run_number}"
                / f"artifacts/{project}/run/checkpoints/epoch=1-step=2.ckpt"
            )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.touch()

    assert len(
        discover_final_checkpoints(tmp_path, artifact_project=project)
    ) == 15


def test_export_manifest_contract():
    manifest = {
        "schema_version": 1,
        "noise_levels": [0.01, 0.05, 0.1],
        "conditions": ["ordinary_heldout", "heldout_phase"],
        "model_count": 15,
        "trajectory_count_per_condition": 8,
    }
    validate_export_manifest(manifest)
    manifest["model_count"] = 14
    with pytest.raises(ValueError, match="fifteen"):
        validate_export_manifest(manifest)


def test_paper_export_manifest_accepts_one_clean_condition():
    manifest = {
        "schema_version": 1,
        "noise_levels": [0.01, 0.05, 0.1],
        "conditions": ["clean_heldout"],
        "model_count": 15,
        "trajectory_count_per_condition": 8,
    }
    validate_export_manifest(manifest, condition_names=("clean_heldout",))

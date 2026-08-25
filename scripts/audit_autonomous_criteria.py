"""Audit C1/C2/C3 on a retained autonomous-benchmark checkpoint."""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import torch
from omegaconf import OmegaConf

from JacobianODE.jacobians.core import initialize_config, seed_everything
from JacobianODE.jacobians.data import create_dataloaders, make_trajectories, postprocess_data
from JacobianODE.jacobians.metrics import mse, r2_score
from JacobianODE.jacobians.training import make_model
from JacobianODE.jacobians.tuning.criteria import (
    compute_all_diagnostics,
    compute_persistence_baseline,
)


def audit_run(
    run_dir: Path,
    *,
    run_id: str | None,
    n_batches: int,
    device: torch.device,
) -> dict[str, object]:
    """Reconstruct one run and evaluate its retained checkpoint."""
    cfg = initialize_config(OmegaConf.load(run_dir / "hydra/.hydra/config.yaml"))
    data_seed = int(cfg.data.flow.random_state)
    model_seed = data_seed + int(cfg.training.run_number)

    seed_everything(data_seed)
    eq, sol, dt = make_trajectories(cfg, save_dir=cfg.data.cache_dir)
    values = postprocess_data(cfg, sol["values"])
    seed_everything(data_seed)
    _, val_dl, _, trajs = create_dataloaders(
        cfg,
        values,
        num_workers=0,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )

    seed_everything(model_seed)
    model = make_model(cfg, dt, eq=eq, mu=0, sigma=1)
    checkpoint_run = run_id if run_id is not None else "*"
    ckpts = sorted(
        glob.glob(str(run_dir / f"artifacts/*/{checkpoint_run}/checkpoints/epoch=*.ckpt"))
    )
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected one canonical checkpoint, found {ckpts}")
    ckpt_path = Path(ckpts[0])
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["state_dict"]

    expected = model.state_dict()
    missing_schema = sorted(set(expected) - set(state))
    unexpected_schema = sorted(set(state) - set(expected))
    shape_mismatches = {
        key: [list(expected[key].shape), list(state[key].shape)]
        for key in sorted(set(expected) & set(state))
        if expected[key].shape != state[key].shape
    }
    incompatible = model.load_state_dict(state, strict=True)
    model.eval().to(device)

    persistence = compute_persistence_baseline(trajs["train_trajs"].sequence)
    seed_everything(data_seed)
    metrics = compute_all_diagnostics(
        model,
        val_dl,
        float(dt),
        n_batches=n_batches,
        use_loop_closure=True,
    )

    jacobian_losses: list[float] = []
    jacobian_r2_scores: list[float] = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_dl):
            if batch_idx >= n_batches:
                break
            batch = batch.to(device)
            true_jacs = model.get_true_jacs(batch)
            pred_jacs = model.get_pred_jacs(batch)
            if isinstance(true_jacs, torch.Tensor):
                true_jacs = true_jacs.detach().cpu().numpy()
            pred_jacs = pred_jacs.detach().cpu().numpy()
            jacobian_losses.append(float(mse(true_jacs, pred_jacs)))
            jacobian_r2_scores.append(
                float(r2_score(true_jacs.flatten(), pred_jacs.flatten()))
            )

    threshold_c2 = math.sqrt(int(cfg.model.params.input_dim))
    threshold_c3 = 0.001
    checkpoint_epoch = checkpoint.get("epoch")
    summary_glob = str(run_dir / f"artifacts/wandb/*-{run_id}/files/wandb-summary.json")
    summary_paths = sorted(glob.glob(summary_glob)) if run_id is not None else []
    if len(summary_paths) != 1:
        raise RuntimeError(f"Expected one recorded summary, found {summary_paths}")
    recorded = json.loads(Path(summary_paths[0]).read_text())
    recorded_epoch = recorded.get("epoch")
    metric_epoch_match = recorded_epoch == checkpoint_epoch
    jacobian_loss = sum(jacobian_losses) / len(jacobian_losses)
    jacobian_r2 = sum(jacobian_r2_scores) / len(jacobian_r2_scores)
    parity_atol = 1e-5
    parity_rtol = 1e-5

    return {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": checkpoint_epoch,
        "recorded_epoch": recorded_epoch,
        "metric_epoch_match": metric_epoch_match,
        "model_class": type(model.model).__name__,
        "dimensions": int(cfg.model.params.input_dim),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "state_tensor_count": len(state),
        "architecture_schema_match": not missing_schema and not unexpected_schema and not shape_mismatches,
        "missing_schema": missing_schema,
        "unexpected_schema": unexpected_schema,
        "shape_mismatches": shape_mismatches,
        "strict_load_missing": list(incompatible.missing_keys),
        "strict_load_unexpected": list(incompatible.unexpected_keys),
        "device": str(device),
        "batches": min(n_batches, len(val_dl)),
        "available_val_batches": len(val_dl),
        "persistence_baseline": persistence,
        "one_step_error": metrics.one_step_error,
        "loop_closure_loss": metrics.loop_closure_loss,
        "fast_eigenvalue_fraction": metrics.fast_eigenvalue_fraction,
        "trajectory_val_loss": metrics.trajectory_val_loss,
        "recorded_trajectory_val_loss": recorded["trajectory val_loss"],
        "trajectory_val_loss_delta": abs(
            metrics.trajectory_val_loss - recorded["trajectory val_loss"]
        ),
        "jacobian_loss": jacobian_loss,
        "recorded_jacobian_loss": recorded["val jac loss"],
        "jacobian_loss_delta": abs(jacobian_loss - recorded["val jac loss"]),
        "jacobian_r2": jacobian_r2,
        "recorded_jacobian_r2": recorded["val jac r2_score"],
        "jacobian_r2_delta": abs(jacobian_r2 - recorded["val jac r2_score"]),
        "parity_atol": parity_atol,
        "parity_rtol": parity_rtol,
        "trajectory_metric_match": metric_epoch_match and math.isclose(
            metrics.trajectory_val_loss,
            recorded["trajectory val_loss"],
            abs_tol=parity_atol,
            rel_tol=parity_rtol,
        ),
        "jacobian_loss_match": metric_epoch_match and math.isclose(
            jacobian_loss,
            recorded["val jac loss"],
            abs_tol=parity_atol,
            rel_tol=parity_rtol,
        ),
        "jacobian_r2_match": metric_epoch_match and math.isclose(
            jacobian_r2,
            recorded["val jac r2_score"],
            abs_tol=parity_atol,
            rel_tol=parity_rtol,
        ),
        "c1_pass": metrics.one_step_error <= persistence,
        "c2_threshold": threshold_c2,
        "c2_pass": metrics.loop_closure_loss is not None and metrics.loop_closure_loss <= threshold_c2,
        "c3_threshold": threshold_c3,
        "c3_pass": metrics.fast_eigenvalue_fraction <= threshold_c3,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    result = audit_run(
        args.run_dir,
        run_id=args.run_id,
        n_batches=args.batches,
        device=device,
    )
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()

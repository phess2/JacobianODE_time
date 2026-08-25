"""Evaluation-only smoke test for the final forced-Duffing protocol."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import lightning as L
import numpy as np
import torch

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import (
    create_heldout_test_dataloader,
    make_heldout_test_trajectories,
)
from JacobianODE.jacobians.nonautonomous import validate_forcing_phase_split
from JacobianODE.jacobians.training import build_test_result_payload, make_model


REQUIRED_METRICS = (
    "trajectory/free_run_mse",
    "jacobian/full_nrmse",
    "jacobian/physical_block_nrmse",
    "jacobian/time_column_nrmse",
    "jacobian/final_row_rms",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-test-batches", type=int, default=2)
    args = parser.parse_args()

    cfg = initialize_config(load_config(overrides=["+experiment=forced_duffing_final"]))
    validate_forcing_phase_split(cfg.evaluation.forcing_phase_split)
    condition_names = list(cfg.evaluation.test_conditions.keys())
    dataloaders = []
    equation = None
    dt = None
    for condition_name in condition_names:
        condition = cfg.evaluation.test_conditions[condition_name]
        condition.num_ics = 2
        current_eq, solution, current_dt = make_heldout_test_trajectories(
            cfg,
            save_dir=str(args.output.parent / "data"),
            heldout_config=condition,
            verbose=False,
        )
        if equation is None:
            equation, dt = current_eq, float(current_dt)
        elif not np.isclose(dt, float(current_dt)):
            raise RuntimeError("Smoke-test held-out time steps differ")
        dataloader, _ = create_heldout_test_dataloader(
            cfg,
            solution["values"],
            heldout_config=condition,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
        )
        dataloaders.append(dataloader)

    seed_everything(int(cfg.data.flow.random_state + cfg.training.run_number))
    model = make_model(cfg, dt, eq=equation, mu=0, sigma=1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.test_condition_names = condition_names
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_test_batches=args.limit_test_batches,
    )
    results = trainer.test(model=model, dataloaders=dataloaders)
    payload = build_test_result_payload(
        cfg,
        results,
        condition_names,
        wandb_run_id="smoke-only",
        wandb_run_name="forced-duffing-final-evaluation-smoke",
    )
    for condition_name in condition_names:
        metrics = payload["conditions"][condition_name]
        for metric in REQUIRED_METRICS:
            value = metrics[metric]
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite smoke metric {condition_name}/{metric}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Smoke evaluation passed: {args.output}")


if __name__ == "__main__":
    main()

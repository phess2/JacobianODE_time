"""Resume the clean linear-forced held-out evaluation from a trained checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
import wandb

from JacobianODE.jacobians.core import initialize_config, load_config, seed_everything
from JacobianODE.jacobians.data import (
    create_heldout_test_dataloader,
    make_heldout_test_trajectories,
)
from JacobianODE.jacobians.nonautonomous import (
    compute_augmented_jacobian_metrics,
    save_time_jacobian_diagnostic,
)
from JacobianODE.jacobians.training import build_test_result_payload, make_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    cfg = initialize_config(load_config(overrides=["+experiment=linear_forced_baseline"]))
    condition_names = list(cfg.evaluation.test_conditions)
    if condition_names != ["clean_heldout"]:
        raise RuntimeError("Expected exactly the clean_heldout baseline condition")
    condition = cfg.evaluation.test_conditions.clean_heldout
    equation, solution, dt = make_heldout_test_trajectories(
        cfg,
        save_dir=cfg.data.cache_dir,
        heldout_config=condition,
        verbose=False,
    )
    values = solution["values"]
    dataloader, _ = create_heldout_test_dataloader(
        cfg,
        values,
        heldout_config=condition,
    )

    seed_everything(int(cfg.data.flow.random_state + cfg.training.run_number))
    model = make_model(cfg, float(dt), eq=equation, mu=0, sigma=1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.test_condition_names = condition_names

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
    )
    model = model.to(trainer.strategy.root_device)
    model_dtype = next(model.parameters()).dtype
    with torch.no_grad():
        predicted = model.get_pred_jacs(
            torch.as_tensor(values, dtype=model_dtype, device=model.device)
        ).cpu().numpy()
    true = equation.jac(values, np.arange(values.shape[1]))
    final_row = predicted[..., equation.time_index, :]
    if not np.all(final_row == 0.0):
        raise RuntimeError("Structured model produced a nonzero final row")

    diagnostic_path = save_time_jacobian_diagnostic(
        values,
        true,
        predicted,
        Path(cfg.evaluation.diagnostic_dir) / "clean_heldout_time_jacobian.png",
        omega=float(equation.omega),
    )
    results = trainer.test(model=model, dataloaders=[dataloader])
    global_jacobian_metrics = compute_augmented_jacobian_metrics(true, predicted)
    metric_prefix = "test/clean_heldout/jacobian/"
    results[0].update(
        {
            f"{metric_prefix}{metric_name}": metric_value
            for metric_name, metric_value in global_jacobian_metrics.items()
        }
    )
    payload = build_test_result_payload(
        cfg,
        results,
        condition_names,
        wandb_run_id=args.run_id,
        wandb_run_name="linear-forced-clean-baseline",
        diagnostic_paths={"clean_heldout": str(diagnostic_path)},
    )

    output_path = Path(cfg.evaluation.results_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(output_path)

    run = wandb.init(
        entity=cfg.wandb_entity,
        project=cfg.wandb_project,
        id=args.run_id,
        resume="allow",
    )
    run.log(
        {"evaluation/clean_heldout_time_jacobian": wandb.Image(str(diagnostic_path))}
    )
    for metric_name, value in payload["conditions"]["clean_heldout"].items():
        run.summary[f"test/clean_heldout/{metric_name}"] = value
    run.summary["evaluation/results_output"] = str(output_path)
    run.finish()
    print(f"Evaluation complete: {output_path}")


if __name__ == "__main__":
    main()

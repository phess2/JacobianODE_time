"""Prepare deterministic development and held-out data for the paper benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from .core import load_config, seed_everything
from .data import (
    create_dataloaders,
    create_heldout_test_dataloader,
    make_heldout_test_trajectories,
    make_trajectories,
)


AUTONOMOUS_SYSTEMS = {
    "van_der_pol": "JacobianODE.dysts_sim.flows.VanDerPol",
    "lorenz": "JacobianODE.dysts_sim.flows.Lorenz",
    "lorenz96_12": "JacobianODE.dysts_sim.flows.Lorenz96Small",
    "lorenz96_32": "JacobianODE.dysts_sim.flows.Lorenz96n32",
    "lorenz96_64": "JacobianODE.dysts_sim.flows.Lorenz96n64",
}


def _safe_output_path(path: str, required_token: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if required_token and required_token not in str(resolved):
        raise ValueError(
            f"Refusing output path without required token {required_token!r}: {resolved}"
        )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _atomic_json_dump(value: dict, filename: Path) -> None:
    fd, temporary = tempfile.mkstemp(
        dir=filename.parent, prefix=f".{filename.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary, filename)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def prepare_data(save_dir: Path) -> dict:
    """Generate/cache all benchmark trajectories and return a checked manifest."""
    manifest = {
        "development": {
            "random_state": 42,
            "num_trajectories": 32,
            "train_trajectories": 26,
            "validation_trajectories": 6,
            "test_trajectories": 0,
        },
        "heldout_test": {
            "random_state": 43,
            "num_trajectories": 8,
            "observation_noise": 0.0,
        },
        "systems": {},
    }

    for system_name, flow_target in AUTONOMOUS_SYSTEMS.items():
        cfg = load_config(
            overrides=[
                "data=dysts",
                f"data.flow._target_={flow_target}",
                f"training.logger.save_dir={save_dir}",
            ]
        )

        development_eq, development_sol, development_dt = make_trajectories(
            cfg, save_dir=str(save_dir), verbose=True
        )
        seed_everything(cfg.data.flow.random_state)
        _, _, _, development_trajs = create_dataloaders(
            cfg,
            development_sol["values"],
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
        )

        heldout_eq, heldout_sol, heldout_dt = make_heldout_test_trajectories(
            cfg, save_dir=str(save_dir), verbose=True
        )
        heldout_loader, heldout_trajs = create_heldout_test_dataloader(
            cfg,
            heldout_sol["values"],
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
        )

        development_counts = {
            split: int(development_trajs[f"{split}_trajs"].sequence.shape[0])
            for split in ("train", "val", "test")
        }
        if development_counts != {"train": 26, "val": 6, "test": 0}:
            raise RuntimeError(
                f"Unexpected development split for {system_name}: {development_counts}"
            )
        if heldout_trajs["test_trajs"].sequence.shape[0] != 8:
            raise RuntimeError(f"Unexpected held-out count for {system_name}")
        if development_dt != heldout_dt:
            raise RuntimeError(f"Development/test dt mismatch for {system_name}")
        if development_eq.__class__ is not heldout_eq.__class__:
            raise RuntimeError(f"Development/test flow mismatch for {system_name}")

        manifest["systems"][system_name] = {
            "flow_target": flow_target,
            "dimension": int(development_sol["values"].shape[-1]),
            "dt": float(development_dt),
            "development_shape": list(development_sol["values"].shape),
            "development_split": development_counts,
            "heldout_shape": list(heldout_sol["values"].shape),
            "heldout_windows_seq25_spacing10": len(heldout_loader.dataset),
        }
        print(
            f"{system_name}: development={development_sol['values'].shape} "
            f"split=26/6/0 heldout={heldout_sol['values'].shape}"
        )

    _atomic_json_dump(manifest, save_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument(
        "--required-path-token",
        default="rphess",
        help="Refuse to write unless the resolved save path contains this token.",
    )
    args = parser.parse_args()
    save_dir = _safe_output_path(args.save_dir, args.required_path_token)
    prepare_data(save_dir)
    print(f"Manifest written to {save_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()

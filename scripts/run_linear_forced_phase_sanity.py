"""Run the phase experiment CLI without a network name-deduplication lookup."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rphess-linear-forced-phase-sanity-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rphess-linear-forced-phase-sanity-cache")

from JacobianODE.jacobians import run_jacobians
from JacobianODE.jacobians.core import load_config
from JacobianODE.jacobians.data import dataloaders as dataloader_module
from JacobianODE.jacobians.training import logging as training_logging


def main() -> None:
    """Invoke the ordinary Hydra entry point with only W&B lookup disabled."""
    training_logging._deduplicate_run_name = (  # noqa: SLF001
        lambda name, project, entity, log: name
    )
    original_create = dataloader_module.create_dataloaders
    original_heldout = dataloader_module.create_heldout_test_dataloader

    def create_single_process(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False, pin_memory=False)
        return original_create(*args, **kwargs)

    def create_heldout_single_process(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False, pin_memory=False)
        return original_heldout(*args, **kwargs)

    dataloader_module.create_dataloaders = create_single_process
    run_jacobians.create_dataloaders = create_single_process
    run_jacobians.create_heldout_test_dataloader = create_heldout_single_process
    overrides = [value for value in sys.argv[1:] if not value.startswith("hydra.")]
    cfg = load_config(overrides=overrides)
    run_jacobians.train_jacobians.__wrapped__(cfg)


if __name__ == "__main__":
    main()

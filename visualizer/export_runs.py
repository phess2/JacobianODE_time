#!/usr/bin/env python3
"""Index JacobianODE job outputs for the local visualizer.

The exporter intentionally uses only the Python standard library. It reads the
small W&B JSON/YAML sidecars and checkpoint filenames; it never opens model
checkpoints or uploads data.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SUMMARY_KEYS = {
    "trajectory val_loss": "trajectoryValLoss",
    "trajectory val r2_score": "trajectoryValR2",
    "trajectory val mase": "trajectoryValMase",
    "val jac r2_score": "jacobianR2",
    "val jac loss": "jacobianLoss",
    "val loop closure loss": "loopClosureLoss",
    "mean val loss": "meanValLoss",
    "percent_improvement": "percentImprovement",
}

SYSTEM_LABELS = {
    "van_der_pol": "Van der Pol",
    "lorenz": "Lorenz",
    "lorenz96_12": "Lorenz–96 · 12D",
    "lorenz96_32": "Lorenz–96 · 32D",
    "lorenz96_64": "Lorenz–96 · 64D",
}


def _number(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def _first_number(pattern: str, text: str) -> float | int | None:
    match = re.search(pattern, text, flags=re.MULTILINE)
    return _number(match.group(1)) if match else None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _dimensions(system: str, config_text: str) -> int:
    configured = _first_number(r"^\s*input_dim:\s*([0-9]+)\s*$", config_text)
    if configured:
        return int(configured)
    if system == "van_der_pol":
        return 2
    if system == "lorenz":
        return 3
    match = re.search(r"lorenz96_(\d+)", system)
    return int(match.group(1)) if match else 3


def _best_checkpoint_loss(seed_dir: Path) -> float | int | None:
    values: list[float] = []
    for path in seed_dir.glob("artifacts/**/checkpoints/traj-best-*.ckpt"):
        match = re.search(r"val_loss=([0-9.eE+-]+)", path.name)
        if match and _number(match.group(1)) is not None:
            values.append(float(match.group(1)))
    return min(values) if values else None


def _wandb_run_id(summary_path: Path | None, seed_dir: Path) -> str:
    if summary_path:
        for parent in summary_path.parents:
            match = re.match(r"(?:offline-)?run-[^-]+-([a-z0-9]+)$", parent.name)
            if match:
                return match.group(1)
    return f"{seed_dir.parent.parent.name}-{seed_dir.parent.name}-{seed_dir.name}"


def index_seed(seed_dir: Path, output_root: Path) -> dict[str, Any]:
    system = seed_dir.parent.parent.name
    noise_text = seed_dir.parent.name.removeprefix("noise_")
    seed_text = seed_dir.name.removeprefix("seed_")
    summaries = sorted(
        seed_dir.glob("artifacts/wandb/**/files/wandb-summary.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    summary_path = summaries[0] if summaries else None
    summary = _read_json(summary_path) if summary_path else {}
    config_path = seed_dir / "hydra" / ".hydra" / "config.yaml"
    config_text = _read_text(config_path)
    output_logs = list(seed_dir.glob("artifacts/wandb/**/files/output.log"))
    output_text = _read_text(output_logs[-1])[-120_000:] if output_logs else ""
    run_id = _wandb_run_id(summary_path, seed_dir)

    metrics: dict[str, Any] = {}
    for source_key, target_key in SUMMARY_KEYS.items():
        value = _number(summary.get(source_key))
        if value is not None:
            metrics[target_key] = value
    if "trajectoryValLoss" not in metrics:
        checkpoint_loss = _best_checkpoint_loss(seed_dir)
        if checkpoint_loss is not None:
            metrics["trajectoryValLoss"] = checkpoint_loss

    has_traceback = "Traceback (most recent call last)" in output_text
    if summary and ("trajectory val_loss" in summary or "mean val loss" in summary):
        status = "complete"
    elif has_traceback:
        status = "failed"
    else:
        status = "running"

    started_at = None
    metadata_paths = list(seed_dir.glob("artifacts/wandb/**/files/wandb-metadata.json"))
    if metadata_paths:
        metadata = _read_json(metadata_paths[-1])
        started_at = metadata.get("startedAt") or metadata.get("started_at")
    if not started_at:
        timestamp_path = summary_path or config_path
        if timestamp_path.exists():
            started_at = datetime.fromtimestamp(
                timestamp_path.stat().st_mtime, tz=timezone.utc
            ).isoformat()

    relative = seed_dir.relative_to(output_root)
    loop_weight = _first_number(r"^\s*loop_closure_weight:\s*([^\s#]+)", config_text)
    model_match = re.search(r"^\s*_target_:\s*JacobianODE\.models\.([^.]+)\.([A-Za-z0-9_]+)", config_text, flags=re.MULTILINE)
    model = model_match.group(2) if model_match else "MLP"

    return {
        "id": run_id,
        "system": system,
        "displaySystem": SYSTEM_LABELS.get(system, system.replace("_", " ").title()),
        "noise": _number(noise_text) or 0,
        "seed": _number(seed_text) or 0,
        "model": f"JacobianODE · {model}",
        "loopWeight": loop_weight or 0,
        "status": status,
        "dimensions": _dimensions(system, config_text),
        "epoch": _number(summary.get("epoch")),
        "runtime": _number(summary.get("_runtime")),
        "startedAt": started_at,
        "sourcePath": str(relative),
        "metrics": metrics,
    }


def export_runs(output_root: Path, destination: Path) -> dict[str, Any]:
    seed_dirs = sorted(
        path
        for path in output_root.glob("*/noise_*/seed_*")
        if path.is_dir()
    )
    runs = [index_seed(path, output_root) for path in seed_dirs]
    counts = {status: sum(run["status"] == status for run in runs) for status in ("complete", "running", "failed")}
    payload = {
        "schema": "jacobianode-visualizer.v1",
        "generatedAt": datetime.now(tz=timezone.utc).isoformat(),
        "summary": {"runs": len(runs), **counts},
        "runs": runs,
        "trajectories": [],
        "jacobianSamples": [],
        "spectra": [],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return payload


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs",
        type=Path,
        default=here.parent / "outputs" / "autonomous_benchmark" / "training" / "jacobianode",
        help="JacobianODE training output root",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=here / "data" / "job-runs.json",
        help="JSON bundle written for the visualizer",
    )
    args = parser.parse_args()
    payload = export_runs(args.outputs.resolve(), args.destination.resolve())
    counts = payload["summary"]
    print(
        f"Indexed {counts['runs']} runs "
        f"({counts['complete']} complete, {counts['running']} running, {counts['failed']} failed)"
    )
    print(f"Wrote {args.destination.resolve()}")


if __name__ == "__main__":
    main()

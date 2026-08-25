"""Collect final forced-Duffing per-seed results without aggregating seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


SELECTED_LAMBDAS = {0.01: 1.0e-4, 0.05: 1.0, 0.1: 1.0}
CONDITIONS = ("ordinary_heldout", "heldout_phase")


def collect(root: Path, *, require_complete: bool = True) -> tuple[list[dict], dict]:
    records: dict[tuple[float, int], dict] = {}
    for path in sorted(root.glob("noise_*/seed_*/results.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        experiment = payload["experiment"]
        key = (float(experiment["observation_noise"]), int(experiment["run_number"]))
        if key in records:
            raise RuntimeError(f"Duplicate final result for {key}")
        expected_lambda = SELECTED_LAMBDAS.get(key[0])
        if expected_lambda is None or not math.isclose(
            float(experiment["lambda_loop"]), expected_lambda, rel_tol=0.0, abs_tol=1e-12
        ):
            raise RuntimeError(f"Unexpected lambda for {key}")
        if set(payload["conditions"]) != set(CONDITIONS):
            raise RuntimeError(f"Incomplete test conditions for {key}")
        payload["local_results_path"] = str(path)
        records[key] = payload

    expected = {(noise, run) for noise in SELECTED_LAMBDAS for run in range(5)}
    missing = sorted(expected - set(records))
    unexpected = sorted(set(records) - expected)
    if unexpected or (require_complete and missing):
        raise RuntimeError(f"Missing={missing}; unexpected={unexpected}")

    rows: list[dict] = []
    run_manifest: list[dict] = []
    for key in sorted(records):
        payload = records[key]
        experiment = payload["experiment"]
        run_manifest.append(
            {
                "observation_noise": key[0],
                "run_number": key[1],
                "model_initialization_seed": experiment["model_initialization_seed"],
                "lambda_loop": experiment["lambda_loop"],
                "wandb_run_id": payload["wandb"]["run_id"],
                "wandb_run_name": payload["wandb"]["run_name"],
                "results_path": payload["local_results_path"],
            }
        )
        for condition_name in CONDITIONS:
            row = {
                "observation_noise": key[0],
                "run_number": key[1],
                "model_initialization_seed": experiment["model_initialization_seed"],
                "lambda_loop": experiment["lambda_loop"],
                "test_condition": condition_name,
                "wandb_run_id": payload["wandb"]["run_id"],
            }
            row.update(payload["conditions"][condition_name])
            rows.append(row)

    manifest = {
        "schema_version": 1,
        "wandb_group": "forced-duffing-final-multiseed-phase-halfcycle-v1",
        "selected_lambdas": {str(key): value for key, value in SELECTED_LAMBDAS.items()},
        "complete": not missing and len(records) == 15,
        "completed_model_count": len(records),
        "row_count": len(rows),
        "missing": missing,
        "runs": run_manifest,
    }
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/nonautonomous_duffing/final")
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    rows, manifest = collect(args.root, require_complete=not args.allow_incomplete)
    args.root.mkdir(parents=True, exist_ok=True)
    csv_path = args.root / "metrics.csv"
    json_path = args.root / "manifest.json"
    if rows:
        leading = [
            "observation_noise",
            "run_number",
            "model_initialization_seed",
            "lambda_loop",
            "test_condition",
            "wandb_run_id",
        ]
        remaining = sorted(set().union(*(row.keys() for row in rows)) - set(leading))
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=leading + remaining)
            writer.writeheader()
            writer.writerows(rows)
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"csv": str(csv_path), "manifest": str(json_path), **manifest}))


if __name__ == "__main__":
    main()

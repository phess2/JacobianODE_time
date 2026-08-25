"""Collect and aggregate paper-matched forced-Duffing final evaluations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


NOISES = (0.01, 0.05, 0.1)
CONDITION = "clean_heldout"


def _load_selected_lambdas(selection_root: Path) -> dict[float, float]:
    selected: dict[float, float] = {}
    for noise in NOISES:
        path = selection_root / f"noise_{noise}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not math.isclose(
            float(payload["observation_noise"]), noise, rel_tol=0.0, abs_tol=1e-12
        ):
            raise RuntimeError(f"Selection report noise mismatch in {path}")
        selected[noise] = float(payload["selected_lambda_loop"])
    return selected


def collect(root: Path, selection_root: Path) -> tuple[list[dict], dict]:
    selected = _load_selected_lambdas(selection_root)
    records: dict[tuple[float, int], dict] = {}
    for path in sorted(root.glob("noise_*/seed_*/results.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        experiment = payload["experiment"]
        key = (float(experiment["observation_noise"]), int(experiment["run_number"]))
        if key in records:
            raise RuntimeError(f"Duplicate final result for {key}")
        if key[0] not in selected or not math.isclose(
            float(experiment["lambda_loop"]),
            selected[key[0]],
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(f"Unexpected lambda for {key}")
        if list(payload["conditions"]) != [CONDITION]:
            raise RuntimeError(f"Unexpected test conditions for {key}")
        payload["local_results_path"] = str(path)
        records[key] = payload

    expected = {(noise, run) for noise in NOISES for run in range(5)}
    missing = sorted(expected - set(records))
    unexpected = sorted(set(records) - expected)
    if missing or unexpected:
        raise RuntimeError(f"Missing={missing}; unexpected={unexpected}")

    rows: list[dict] = []
    runs: list[dict] = []
    for key in sorted(records):
        payload = records[key]
        experiment = payload["experiment"]
        metrics = payload["conditions"][CONDITION]
        row = {
            "observation_noise": key[0],
            "run_number": key[1],
            "model_initialization_seed": experiment["model_initialization_seed"],
            "lambda_loop": experiment["lambda_loop"],
            "test_condition": CONDITION,
            "wandb_run_id": payload["wandb"]["run_id"],
            **metrics,
        }
        rows.append(row)
        runs.append(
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

    metric_names = sorted(
        key
        for key, value in rows[0].items()
        if key
        not in {
            "observation_noise",
            "run_number",
            "model_initialization_seed",
            "lambda_loop",
            "test_condition",
            "wandb_run_id",
        }
        and isinstance(value, (int, float))
    )
    aggregates: dict[str, dict[str, dict[str, float]]] = {}
    for noise in NOISES:
        noise_rows = [row for row in rows if row["observation_noise"] == noise]
        aggregates[str(noise)] = {}
        for metric in metric_names:
            values = [float(row[metric]) for row in noise_rows]
            finite = [value for value in values if math.isfinite(value)]
            aggregates[str(noise)][metric] = {
                "mean": statistics.fmean(finite) if finite else float("nan"),
                "sd": statistics.stdev(finite) if len(finite) > 1 else float("nan"),
                "n": len(finite),
            }

    manifest = {
        "schema_version": 1,
        "wandb_project": "JacobianODE-nonautonomous-duffing-paper-match",
        "wandb_group": "forced-duffing-paper-match-final-multiseed",
        "selected_lambdas": {str(key): value for key, value in selected.items()},
        "complete": len(records) == 15,
        "completed_model_count": len(records),
        "heldout_trajectory_count_per_model": 8,
        "test_condition": CONDITION,
        "runs": runs,
        "metrics_mean_sample_sd": aggregates,
    }
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/nonautonomous_duffing_paper_match/final"),
    )
    parser.add_argument(
        "--selection-root",
        type=Path,
        default=Path("outputs/nonautonomous_duffing_paper_match/tuning/selection"),
    )
    args = parser.parse_args()

    rows, manifest = collect(args.root, args.selection_root)
    args.root.mkdir(parents=True, exist_ok=True)
    csv_path = args.root / "metrics.csv"
    json_path = args.root / "manifest.json"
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
    json_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(csv_path), "manifest": str(json_path), **manifest}))


if __name__ == "__main__":
    main()

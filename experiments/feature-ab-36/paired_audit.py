"""Resumable paired-bootstrap audit of completed Feature A/B 36 checkpoints.

This script never trains or rewrites model artifacts.  It compares each saved
validation prediction against the matching frozen F2-192 prediction and
checkpoints every completed comparison to CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "f2-multioutput-core"))

from run_core_retraining import paired_bootstrap


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields = ["family", "algorithm", "train_replica", "observed_delta", "bootstrap_mean", "ci_low", "ci_high", "replicates", "unit"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
    target = args.output / "paired_bootstrap.csv"
    rows: list[dict[str, object]] = []
    if target.exists():
        with target.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    done = {(str(row["family"]), str(row["algorithm"]), int(row["train_replica"])) for row in rows}
    for family_row in metrics["rows"]:
        if family_row["status"] != "completed_verified":
            continue
        family = str(family_row["family"])
        for algorithm in ("catboost", "xgboost"):
            for replica in (1, 2, 3):
                key = (family, algorithm, replica)
                if key in done:
                    continue
                candidate = args.output / family / f"{algorithm}_train_{replica}" / "validation_predictions.npz"
                baseline = args.baseline / f"{algorithm}_train_{replica}" / "validation_predictions.npz"
                result = paired_bootstrap(candidate, baseline, 20261101 + replica)
                rows.append({"family": family, "algorithm": algorithm, "train_replica": replica, **result})
                write_rows(target, rows)
                print(f"paired bootstrap complete: {family} {algorithm} train_{replica}", flush=True)
    if len(rows) != 180:
        raise RuntimeError(f"expected 180 completed-model comparisons, found {len(rows)}")


if __name__ == "__main__":
    main()

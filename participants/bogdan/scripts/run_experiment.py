"""Run a published historical series through its compatible entry point."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNNERS = {
    "feature-matrix-v2": "participants/bogdan/research/hft_micro/run_feature_matrix.py",
    "f2-decomposition-v1": "participants/bogdan/research/hft_micro/run_f2_decomposition.py",
    "f2-scaling-v1": "participants/bogdan/research/hft_micro/run_f2_scaling.py",
    "wave1-v1": "participants/bogdan/research/hft_micro/run_wave1.py",
    "wave2-v1": "participants/bogdan/research/hft_micro/run_wave2.py",
    "wave3-v1": "participants/bogdan/research/hft_micro/run_wave3.py",
    "wave4-v1": "participants/bogdan/research/hft_micro/run_wave4_combined.py",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", choices=sorted(RUNNERS), required=True)
    parser.add_argument(
        "args", nargs=argparse.REMAINDER, help="arguments passed unchanged to the compatible runner"
    )
    args = parser.parse_args()
    command = [sys.executable, str(ROOT / RUNNERS[args.series]), *args.args]
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()

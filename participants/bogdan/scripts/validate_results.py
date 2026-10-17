"""Validate the participant registry and regenerate its derived views."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from participants.bogdan.src.evaluation.registry import generate_outputs  # noqa: E402


def main() -> None:
    series = generate_outputs(
        ROOT / "participants/bogdan/registry", ROOT / "participants/bogdan/RESULTS.md"
    )
    print(f"validated runs and generated {len(series)} series")


if __name__ == "__main__":
    main()

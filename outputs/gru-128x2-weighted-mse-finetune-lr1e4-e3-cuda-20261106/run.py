"""Run training and best-checkpoint analysis with explicit phase status."""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

out = Path(__file__).resolve().parent


def status_update(**values):
    path = out / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(values)
    status["updated_msk"] = datetime.now(ZoneInfo("Europe/Moscow")).isoformat()
    temp = out / "orchestrator-status.tmp"
    temp.write_text(json.dumps(status, indent=2))
    os.replace(temp, path)


try:
    with (out / "train.log").open("x") as log:
        subprocess.run(
            [sys.executable, "-u", str(out / "train.py"), str(out / "launch-config.yaml")],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    status_update(state="running", phase="best-checkpoint-analysis", training_completed=True)
    with (out / "analysis.log").open("x") as log:
        commands = [
            [str(out / "select_best.py")],
            [
                str(out / "compare_calibration.py"),
                "--artifact",
                str(out / "best-mini-artifact"),
                "--output",
                str(out / "best-mini-calibration-comparison.json"),
            ],
        ]
        for arguments in commands:
            subprocess.run(
                [sys.executable, "-u", *arguments], stdout=log, stderr=subprocess.STDOUT, check=True
            )
    comparison = json.loads((out / "best-mini-calibration-comparison.json").read_text())
    best = json.loads((out / "best-mini-candidate.json").read_text())["selected"]
    status_update(
        state="completed",
        phase="completed",
        best_checkpoint=best,
        best_raw_wp=comparison["raw"]["weighted_pearson"],
        best_calibrated_wp=comparison["calibrated"]["weighted_pearson"],
    )
except BaseException as error:
    status_update(state="failed", error=f"{type(error).__name__}: {error}")
    raise

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from hft.configuration import resolve_path
from hft.models import GRUModel, load_model

from .export import export_gru

MAX_SUBMISSION_BYTES = 20_000_000


def build_submission(artifact: Path, output: Path, *, project_root: Path) -> dict[str, object]:
    artifact = resolve_path(project_root, str(artifact))
    output = resolve_path(project_root, str(output))
    if output.exists():
        raise FileExistsError(f"submission already exists: {output}")
    model = load_model(artifact)
    if not isinstance(model, GRUModel):
        raise ValueError("first-stage submission export supports GRU only")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging)
        export_gru(model, root / "model.onnx")
        (root / "solution.py").write_bytes(Path(__file__).with_name("runtime.py").read_bytes())
        metadata = {
            "format_version": 2,
            "input_size": model.input_size,
            "feature_columns": model.feature_columns,
            "hidden_size": model.architecture["hidden_size"],
            "num_layers": model.architecture["num_layers"],
        }
        (root / "deployment.json").write_text(json.dumps(metadata), encoding="utf-8")
        candidate = root / "submission.zip"
        with zipfile.ZipFile(candidate, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("solution.py", "model.onnx", "deployment.json"):
                archive.write(root / name, name)
        size = candidate.stat().st_size
        if size > MAX_SUBMISSION_BYTES:
            raise ValueError(f"submission exceeds {MAX_SUBMISSION_BYTES} bytes")
        extracted = root / "extracted"
        with zipfile.ZipFile(candidate) as archive:
            if set(archive.namelist()) != {"solution.py", "model.onnx", "deployment.json"}:
                raise ValueError("unexpected archive members")
            archive.extractall(extracted)
        states = (
            np.random.default_rng(42).normal(0, 0.2, (128, model.input_size)).astype(np.float32)
        )
        np.save(extracted / "probe.npy", states, allow_pickle=False)
        (extracted / "check.py").write_bytes(
            Path(__file__).with_name("check_runtime.py").read_bytes()
        )
        result = subprocess.run(
            [sys.executable, "-I", str(extracted / "check.py"), str(extracted)],
            cwd=extracted,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise ValueError(f"isolated submission check failed: {result.stderr}")
        actual = np.load(extracted / "actual.npy", allow_pickle=False)
        predictor = model.create_predictor()
        expected = np.stack([predictor.predict_step(state) for state in states])[99:]
        expected = np.concatenate([expected, expected])
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        timing = json.loads((extracted / "timing.json").read_text(encoding="utf-8"))
        report = dict(
            artifact=str(artifact),
            output=str(output),
            size_bytes=size,
            isolated_check=True,
            max_absolute_error=float(np.max(np.abs(actual - expected))),
            probe_steps=timing["processed_steps"],
            probe_steps_per_second=timing["processed_steps"] / timing["elapsed_seconds"],
            full_test_runtime_verified=False,
            target_linux_verified=False,
        )
        if os.name == "nt":
            candidate.rename(output)  # Windows rename fails if the destination exists.
        else:
            os.link(candidate, output)
    return report


def build_submission_from_config(cfg: DictConfig) -> dict:
    return build_submission(
        Path(cfg.outputs.artifact),
        Path(cfg.outputs.submission),
        project_root=Path(cfg.project_root).resolve(),
    )

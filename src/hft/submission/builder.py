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
from hft.models import DeepLOBModel, GRUModel, PretrainedGRUModel, XGBoostModel, load_model

from .export import export_boosting, export_deeplob, export_gru, export_pretrained_gru

MAX_SUBMISSION_BYTES = 20_000_000


def build_submission(artifact: Path, output: Path, *, project_root: Path) -> dict[str, object]:
    artifact = resolve_path(project_root, str(artifact))
    output = resolve_path(project_root, str(output))
    if output.exists():
        raise FileExistsError(f"submission already exists: {output}")
    model = load_model(artifact)
    if not isinstance(model, (GRUModel, PretrainedGRUModel, DeepLOBModel, XGBoostModel)):
        raise ValueError("submission export supports GRU, DeepLOB and XGBoost")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging)
        exporter = (
            export_pretrained_gru
            if isinstance(model, PretrainedGRUModel)
            else export_boosting
            if isinstance(model, XGBoostModel)
            else export_deeplob
            if isinstance(model, DeepLOBModel)
            else export_gru
        )
        exporter(model, root / "model.onnx")
        code = Path(__file__).with_name("runtime.py").read_text()
        if isinstance(model, XGBoostModel):
            import inspect

            from hft.models.boosting import (
                A192FeatureState,
                BoostingFeatureState,
            )

            code = code.replace(
                "A192FeatureState = None  # __BOOSTING_FEATURE_STATE__",
                inspect.getsource(A192FeatureState).rstrip(),
            )
            if model.feature_recipe != "a192-v1":
                code = code.replace(
                    "BoostingFeatureState = None  # __EXTENDED_BOOSTING_STATE__",
                    inspect.getsource(BoostingFeatureState).rstrip(),
                ).replace(
                    "BOOSTING_SCHEMAS = {}  # __BOOSTING_SCHEMAS__",
                    "BOOSTING_SCHEMAS = " + repr(BoostingFeatureState.SCHEMA_HASHES),
                )
        (root / "solution.py").write_text(code)
        metadata = {
            "input_size": model.input_size,
            "feature_columns": model.feature_columns,
        }
        if isinstance(model, XGBoostModel):
            from hft.models.boosting import _parameter_hash, _schema_hash

            metadata.update(
                format_version=5 if model.feature_recipe == "a192-v1" else 6,
                kind="boosting",
                engine="xgboost_onnx",
                feature_names=list(model.feature_names),
                feature_schema_sha256=_schema_hash(model.feature_names),
            )
            if model.feature_recipe != "a192-v1":
                metadata.update(
                    feature_recipe=model.feature_recipe,
                    feature_parameters=model.feature_parameters,
                    feature_parameters_sha256=_parameter_hash(model.feature_parameters),
                )
        elif isinstance(model, PretrainedGRUModel):
            from hft.models.gru import pretrained_gru_states

            metadata.update(
                format_version=7,
                kind="gru",
                engine="onnxruntime",
                model_ref=model.model_ref,
                states=pretrained_gru_states(),
                source_sha256=model.source_sha256,
                calibration=model.calibration,
            )
        elif isinstance(model, DeepLOBModel):
            metadata.update(
                format_version=4,
                kind="deeplob",
                states=[
                    dict(
                        input=f"state_{i}",
                        output=f"next_state_{i}",
                        shape=list(state.shape),
                        dtype="float32",
                    )
                    for i, state in enumerate(model.network.initial_state(1))
                ],
            )
        else:
            metadata.update(
                format_version=2,
                hidden_size=model.architecture["hidden_size"],
                num_layers=model.architecture["num_layers"],
            )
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
            np.random.default_rng(42)
            .normal(0, 0.2, (20000 if isinstance(model, XGBoostModel) else 128, model.input_size))
            .astype(np.float32)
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
            timeout=(
                180 if isinstance(model, XGBoostModel) and model.feature_recipe != "a192-v1" else 60
            ),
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

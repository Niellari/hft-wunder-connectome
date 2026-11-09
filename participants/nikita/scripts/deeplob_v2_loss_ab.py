"""Kaggle A/B orchestration for DeepLOB v2 using the shared hft trainer."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from participants.nikita.scripts.gru_baseline_shared import apply_head, file_sha256

from hft.configuration import compose_notebook_config
from hft.data import SequenceDataset
from hft.models import DeepLOBModel, TrainingConfig
from hft.submission.builder import MAX_SUBMISSION_BYTES, build_submission

LOSS_NAMES = ("weighted_mse", "tail_weighted_mse")


def create_matched_v2_models(repo_root: Path, *, seed: int = 42) -> dict[str, DeepLOBModel]:
    """Instantiate the repository's DeepLOB v2 preset twice with identical weights."""
    repo_root = Path(repo_root)
    config_dir = repo_root / "participants/nikita/notebooks/configs"
    cfg = compose_notebook_config(config_dir, "model_deeplob", project_root=repo_root)
    models = {}
    for loss_name in LOSS_NAMES:
        torch.manual_seed(seed)
        model = instantiate(cfg.model)
        if not isinstance(model, DeepLOBModel):
            raise TypeError("DeepLOB v2 config did not create DeepLOBModel")
        model.resolved_config = OmegaConf.to_container(cfg, resolve=True)
        models[loss_name] = model
    first, second = (models[name] for name in LOSS_NAMES)
    if first.architecture != second.architecture or any(
        not torch.equal(value, second.network.state_dict()[name])
        for name, value in first.network.state_dict().items()
    ):
        raise ValueError("DeepLOB A/B models do not start from identical weights")
    return models


def train_one_deeplob_pass(
    model: DeepLOBModel,
    train_path: Path,
    work_dir: Path,
    *,
    loss_name: str,
    device: str = "cuda",
    batch_size: int = 32,
    chunk_length: int = 100,
    learning_rate: float = 1e-3,
    seed: int = 42,
    checkpoint_every_groups: int = 25,
    max_sequences: int | None = None,
) -> tuple[DeepLOBModel, dict]:
    """Run one shared fit or resume a matching DeepLOB checkpoint."""
    if loss_name not in LOSS_NAMES:
        raise ValueError("unknown DeepLOB A/B loss")
    if checkpoint_every_groups < 1:
        raise ValueError("checkpoint_every_groups must be positive")
    train_path, work_dir = Path(train_path), Path(work_dir)
    data = SequenceDataset(train_path, max_sequences=max_sequences)
    work_dir.mkdir(parents=True, exist_ok=True)
    artifact = work_dir / "trained-model"
    run_root = work_dir / "training-runs"
    manifest = work_dir / "training-inputs.json"
    identity = {
        "train_sha256": file_sha256(train_path),
        "sequence_ids": list(data.sequence_ids),
        "architecture": model.architecture,
        "loss_name": loss_name,
        "batch_size": batch_size,
        "chunk_length": chunk_length,
        "learning_rate": learning_rate,
        "seed": seed,
        "max_sequences": max_sequences,
    }
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("DeepLOB training inputs differ from this run's manifest")
    elif artifact.exists() or run_root.exists():
        raise ValueError("DeepLOB artifacts exist without an input manifest")
    else:
        manifest.write_text(json.dumps(identity, indent=2, allow_nan=False))

    if artifact.exists():
        restored = DeepLOBModel.load(artifact)
        return restored, {
            "artifact": str(artifact),
            "trained_sequences": len(data.sequence_ids),
            "history": asdict(restored.history[-1]),
            "reused": True,
        }

    run_root.mkdir(exist_ok=True)
    runs = sorted(run_root.glob("run-*"))
    checkpoints = sorted(
        (checkpoint for run in runs for checkpoint in run.glob("batch-*")),
        key=lambda path: (int(path.name.removeprefix("batch-")), path.parent.name),
    )
    mode = "resume" if checkpoints else "fresh"
    if checkpoints:
        model = DeepLOBModel.load(checkpoints[-1])
    config = TrainingConfig(
        epochs=1,
        batch_size=batch_size,
        chunk_length=chunk_length,
        learning_rate=learning_rate,
        weight_decay=0.0,
        gradient_clip=1.0,
        device=device,
        seed=seed,
        mode=mode,
        strategy="single",
        loss={"name": loss_name},
        checkpoint_every_batches=checkpoint_every_groups * batch_size,
        log_every_sequences=batch_size,
        train_history_every_batches=batch_size,
        validation_every_batches=0,
        stability={"mode": "raise"},
    )
    model.fit(data, training=config, checkpoint_dir=run_root / f"run-{len(runs) + 1:04d}")
    model.save(artifact)
    model.network.cpu()
    return model, {
        "artifact": str(artifact),
        "trained_sequences": len(data.sequence_ids),
        "history": asdict(model.history[-1]),
        "reused": False,
    }


HEAD_WRAPPER = """
# Output-only calibration around the checked hft DeepLOB runtime.
import json as _head_json
from pathlib import Path as _HeadPath
import numpy as _head_np

_BasePredictionModel = PredictionModel


class PredictionModel(_BasePredictionModel):
    def __init__(self):
        super().__init__()
        self._head = _head_json.loads(
            (_HeadPath(__file__).resolve().parent / "head.json").read_text(encoding="utf-8")
        )
        self._coefficients = _head_np.asarray(self._head["coefficients"], dtype=_head_np.float64)
        if self._coefficients.shape != (2, 2) or not _head_np.isfinite(self._coefficients).all():
            raise ValueError("invalid output head coefficients")

    def predict(self, data_point):
        raw = super().predict(data_point)
        if raw is None:
            return None
        values = self._coefficients[:, 0] * raw + self._coefficients[:, 1]
        if self._head["kind"] == "sigmoid":
            values = 2.0 * _head_np.tanh(values / 2.0)
        elif self._head["kind"] != "linear":
            raise ValueError("unknown output head")
        result = _head_np.asarray(values, dtype=_head_np.float32)
        if not _head_np.isfinite(result).all():
            raise ValueError("nonfinite calibrated prediction")
        return result
"""


def _load_solution(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load DeepLOB submission runtime")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def _probe_submission_pair(raw_zip: Path, head_zip: Path, kind: str, coefficients: list) -> None:
    """Check a calibrated ZIP against the checked raw runtime on streaming inputs."""
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        for label, path in (("raw", raw_zip), ("head", head_zip)):
            folder = root / label
            folder.mkdir()
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"corrupt DeepLOB {label} submission")
                archive.extractall(folder)
        raw = _load_solution(root / "raw/solution.py", "deeplob_raw_probe")
        calibrated = _load_solution(root / "head/solution.py", "deeplob_head_probe")
        features = np.random.default_rng(7).normal(size=(110, 112)).astype(np.float32)
        raw_values, calibrated_values = [], []
        for step, state in enumerate(features):
            point = SimpleNamespace(
                seq_ix=1, step_in_seq=step, need_prediction=step >= 99, state=state
            )
            first, second = raw.predict(point), calibrated.predict(point)
            if step < 99 and (first is not None or second is not None):
                raise ValueError("DeepLOB submission predicted during warmup")
            if step >= 99:
                raw_values.append(first)
                calibrated_values.append(second)
        expected = apply_head(np.stack(raw_values), kind, coefficients)
        np.testing.assert_allclose(np.stack(calibrated_values), expected, rtol=1e-5, atol=1e-6)


def export_deeplob_submissions(
    artifact: Path,
    work_dir: Path,
    report: dict,
    *,
    project_root: Path,
) -> dict[str, Path]:
    """Build checked raw DeepLOB ZIP, then add two independently checked heads."""
    artifact, work_dir = Path(artifact), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_zip = work_dir / "submission-raw.zip"
    if not raw_zip.exists():
        build_submission(artifact, raw_zip, project_root=Path(project_root))
    outputs = {"raw": raw_zip}
    with zipfile.ZipFile(raw_zip) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != {
            "solution.py", "model.onnx", "deployment.json"
        }:
            raise ValueError("invalid raw DeepLOB submission")
        raw_files = {name: archive.read(name) for name in archive.namelist()}
    for kind in ("linear", "sigmoid"):
        coefficients = report["coefficients"][kind]
        head = {"kind": kind, "coefficients": coefficients}
        target = work_dir / f"submission-{kind}.zip"
        if target.exists():
            with zipfile.ZipFile(target) as archive:
                if json.loads(archive.read("head.json")) != head:
                    raise ValueError(f"existing {kind} ZIP has different head coefficients")
        else:
            with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("solution.py", raw_files["solution.py"].decode() + HEAD_WRAPPER)
                archive.writestr("model.onnx", raw_files["model.onnx"])
                archive.writestr("deployment.json", raw_files["deployment.json"])
                archive.writestr("head.json", json.dumps(head, allow_nan=False))
        if target.stat().st_size > MAX_SUBMISSION_BYTES:
            raise ValueError(f"DeepLOB {kind} submission exceeds size limit")
        _probe_submission_pair(raw_zip, target, kind, coefficients)
        outputs[kind] = target
    return outputs

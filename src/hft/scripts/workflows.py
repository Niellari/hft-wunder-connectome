"""Connects Hydra configurations to train/evaluate commands.

These adapters resolve paths, build datasets and models, and publish outputs.
Training mathematics and validation metrics live in their respective modules;
notebooks can call model.fit and evaluate directly without these CLI adapters.
"""

import json
import os
import tempfile
from pathlib import Path

from hydra.utils import get_object, instantiate
from omegaconf import DictConfig, OmegaConf

from hft.configuration import resolve_path
from hft.data import SequenceDataset
from hft.evaluation import evaluate
from hft.models import BaseModel, PyTorchModel, TrainingConfig, load_model


def write_report(path: Path, report: dict):
    if path.exists():
        raise FileExistsError(f"report already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        if os.name == "nt":
            temporary.rename(path)  # Windows rename preserves existing destinations.
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _dataset(cfg, split):
    root = Path(cfg.project_root).resolve()
    mask = cfg.data.valid_mask if split == "valid" else None
    return SequenceDataset(
        resolve_path(root, cfg.data[split]),
        mask_path=resolve_path(root, mask) if mask else None,
        max_sequences=cfg.data.max_sequences,
        feature_columns=cfg.data.get("feature_columns"),
    )


def train_from_config(cfg: DictConfig) -> Path:
    root = Path(cfg.project_root).resolve()
    artifact = resolve_path(root, cfg.outputs.artifact)
    if artifact.exists() and (not artifact.is_dir() or any(artifact.iterdir())):
        raise FileExistsError(f"artifact already exists: {artifact}")
    model_config = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    train_data = _dataset(cfg, "train")
    target = get_object(model_config["_target_"])
    owner = getattr(target, "__self__", None)
    is_model_loader = (
        getattr(target, "__name__", None) == "load"
        and isinstance(owner, type)
        and issubclass(owner, BaseModel)
    )
    if target is load_model or is_model_loader:
        if not model_config.get("path"):
            raise ValueError("model.path is required for artifact loading")
        model_config.path = str(resolve_path(root, model_config.path))
    elif isinstance(target, type) and issubclass(target, PyTorchModel):
        width = len(train_data.feature_columns)
        configured = model_config.get("input_size")
        if configured is not None and configured != width:
            raise ValueError("model input_size does not match data feature columns")
        model_config.input_size = width
    model = instantiate(model_config)
    model.resolved_config = {**model.resolved_config, **OmegaConf.to_container(cfg, resolve=True)}
    validation_enabled = cfg.data.get("valid") is not None and cfg.data.get(
        "validation_during_fit", True
    )
    checkpoint_path = cfg.outputs.get("checkpoints")
    model.fit(
        train_data,
        val_data=_dataset(cfg, "valid") if validation_enabled else None,
        training=TrainingConfig.from_config(cfg.training),
        checkpoint_dir=resolve_path(root, checkpoint_path) if checkpoint_path else None,
    )
    model.save(artifact)
    return artifact


def evaluate_from_config(cfg: DictConfig, *, validation_only: bool = False) -> dict[str, object]:
    root = Path(cfg.project_root).resolve()
    report_path = resolve_path(root, cfg.outputs.report)
    if report_path.exists():
        raise FileExistsError(f"report already exists: {report_path}")
    split = "valid" if validation_only else cfg.data.split
    if split not in {"train", "valid"}:
        raise ValueError("local evaluation supports labeled train or valid only")
    artifact = resolve_path(root, cfg.outputs.artifact)
    report = evaluate(
        load_model(artifact),
        _dataset(cfg, split),
        split=split,
        scoring_policy="official" if validation_only else cfg.data.scoring_policy,
        artifact=str(artifact),
        max_sequences=cfg.data.max_sequences,
    )
    write_report(report_path, report)
    return report

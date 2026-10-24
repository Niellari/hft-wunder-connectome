"""Atomic two-file artifacts for registered PyTorch models."""

import json
import pickle
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from omegaconf import OmegaConf

from hft.models import training
from hft.models.base import PyTorchModel
from hft.utils import TARGET_COLUMNS


def save_model(
    model: PyTorchModel,
    path: Path,
    *,
    training_state: training.TrainingState | None = None,
    best_weights: Mapping[str, torch.Tensor] | None = None,
    validation_report: dict | None = None,
    full_validation_report: dict | None = None,
) -> None:
    """Publishes current/best tensors and one metadata dictionary atomically.

    Args:
        model: Registered PyTorch model holding the current weights.
        path: New or empty output directory.
        training_state: Completed-batch position for continuation, if any.
        best_weights: Previous best epoch-end weights for continuation.
        validation_report: Optional mini-validation report.
        full_validation_report: Optional epoch-end validation report.

    Raises:
        FileExistsError: The directory contains an existing artifact.
        ValueError: The model type, state or best weights are inconsistent.
    """
    if PyTorchModel.registry.get(model.model_kind) is not type(model):
        raise ValueError("model kind must identify its registered class")
    if training_state is not None:
        training_state = training.TrainingState.from_dict(training_state.to_dict())
        if (training_state.best_epoch is None) != (best_weights is None):
            raise ValueError("best weights must match best validation state")
    if best_weights is not None:
        validate_best_weights(model, best_weights)
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        format_version=3,
        kind=model.model_kind,
        architecture=model.architecture,
        input_schema=dict(
            input_size=model.input_size,
            feature_columns=list(model.feature_columns)
            if model.feature_columns is not None
            else None,
        ),
        target_columns=list(TARGET_COLUMNS),
        weights="weights.pt",
        resolved_config=model.resolved_config,
        selected_epoch=None if training_state is not None else model.selected_epoch,
        history=training_state.history
        if training_state is not None
        else [asdict(r) for r in model.history],
        training_state=training_state.to_dict() if training_state is not None else None,
        validation=validation_report,
        full_validation=full_validation_report,
    )
    # Validate finiteness before writing either file; YAML otherwise accepts NaN.
    json.dumps(metadata, allow_nan=False)
    weights = {"current": {k: v.detach().cpu() for k, v in model.network.state_dict().items()}}
    if best_weights is not None:
        weights["best"] = {k: v.detach().cpu().clone() for k, v in best_weights.items()}
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "artifact"
        temporary.mkdir()
        torch.save(weights, temporary / "weights.pt")
        OmegaConf.save(OmegaConf.create(metadata), temporary / "metadata.yaml")
        if path.exists():
            path.rmdir()
        temporary.rename(path)


def load_model(path: Path) -> PyTorchModel:
    """Loads model weights, the external feature schema and saved checkpoint history."""
    path = Path(path).resolve()
    if not (path / "metadata.yaml").exists():
        raise ValueError("unsupported artifact layout: metadata.yaml is required")
    metadata = OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"), resolve=True)
    if (
        not isinstance(metadata, dict)
        or metadata.get("format_version") != 3
        or metadata.get("target_columns") != list(TARGET_COLUMNS)
        or metadata.get("weights") != "weights.pt"
    ):
        raise ValueError("unsupported or incompatible artifact metadata")
    schema = metadata.get("input_schema")
    if not isinstance(schema, dict) or set(schema) != {"input_size", "feature_columns"}:
        raise ValueError("invalid feature input schema")
    width, columns = schema["input_size"], schema["feature_columns"]
    if (
        type(width) is not int
        or width <= 0
        or (
            columns is not None
            and (
                not isinstance(columns, list)
                or len(columns) != width
                or any(not isinstance(name, str) or not name for name in columns)
                or len(set(columns)) != len(columns)
            )
        )
    ):
        raise ValueError("invalid feature input schema")
    model_type = PyTorchModel.registry.get(metadata.get("kind"))
    if model_type is None:
        raise ValueError("unknown model kind; import its registered model class before loading")
    if (path / "weights.pt").resolve().parent != path:
        raise ValueError("weights path escapes artifact directory")
    try:
        model = model_type(**metadata["architecture"])
        model.validate_input_schema(width, columns)
        model.feature_columns = tuple(columns) if columns is not None else None
        weights = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        if (
            not isinstance(weights, Mapping)
            or "current" not in weights
            or set(weights) - {"current", "best"}
        ):
            raise ValueError("invalid artifact weight container")
        model.network.load_state_dict(weights["current"])
        model.resolved_config = metadata["resolved_config"]
        if not isinstance(model.resolved_config, dict):
            raise ValueError("invalid resolved configuration")
        model.history = [training.EpochRecord(**v) for v in metadata.get("history", [])]
    except (OSError, EOFError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError("incompatible model architecture, metadata or weights") from error
    model.network.eval()
    model.fitted = True
    model.selected_epoch = metadata.get("selected_epoch")
    payload = metadata.get("training_state")
    if payload is not None:
        state = training.TrainingState.from_dict(payload)
        best = weights.get("best")
        if (state.best_epoch is None) != (best is None):
            raise ValueError("best weights must match best validation state")
        if best is not None:
            validate_best_weights(model, best)
        model.validation_history = deepcopy(state.validation_history)
        model._resume_state = state
        model._resume_best_weights = best
        model._checkpoint_origin = path
        model._resume_architecture = deepcopy(model.architecture)
    return model


def validate_best_weights(model, weights: Mapping[str, torch.Tensor]) -> None:
    candidate = deepcopy(model.network).cpu()
    try:
        candidate.load_state_dict(weights)
        if not all(torch.isfinite(value).all() for value in candidate.state_dict().values()):
            raise ValueError("nonfinite best model weights")
    except (RuntimeError, TypeError, KeyError, AttributeError) as error:
        raise ValueError("incompatible best model weights") from error

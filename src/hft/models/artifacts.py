"""Atomic two-file artifacts for registered PyTorch models."""

import json
import os
import pickle
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import sleep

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
    training_payload: Mapping | None = None,
    best_weights: Mapping[str, torch.Tensor] | None = None,
    validation_report: dict | None = None,
    full_validation_report: dict | None = None,
) -> None:
    """Publishes current/best tensors and one metadata dictionary atomically.

    Args:
        model: Registered PyTorch model holding the current weights.
        path: New or empty output directory.
        training_state: Completed-batch position for continuation, if any.
        training_payload: Optimizer and RNG matching the current checkpoint weights.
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
        if training_payload is None:
            training_payload = getattr(model, "_training_payload", None)
    elif training_payload is not None:
        raise ValueError("training payload requires a matching training state")
    if training_payload is not None:
        if not isinstance(training_payload, Mapping) or set(training_payload) != {
            "optimizer",
            "rng",
        }:
            raise ValueError("invalid training payload fields")
        if not all(isinstance(value, Mapping) for value in training_payload.values()):
            raise ValueError("invalid optimizer or RNG state")
        _validate_tensor_payload(training_payload)
    if best_weights is not None:
        validate_best_weights(model, best_weights)
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        format_version=4,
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
        training_state=training_state.to_dict() if training_state is not None else None,
        validation=validation_report,
        full_validation=full_validation_report,
    )
    if training_state is None:
        metadata.update(
            history=[asdict(record) for record in model.history],
            train_history=deepcopy(getattr(model, "train_history", [])),
            validation_history=deepcopy(model.validation_history),
            stage_id=getattr(model, "stage_id", "legacy"),
            provenance=deepcopy(getattr(model, "provenance", {})),
        )
    # Validate finiteness before writing either file; YAML otherwise accepts NaN.
    json.dumps(metadata, allow_nan=False)
    weights = {"current": {k: v.detach().cpu() for k, v in model.network.state_dict().items()}}
    _validate_tensor_payload(weights["current"])
    if best_weights is not None:
        weights["best"] = {k: v.detach().cpu().clone() for k, v in best_weights.items()}
    if training_payload is not None:
        weights.update(_cpu_payload(training_payload))
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "artifact"
        temporary.mkdir()
        torch.save(weights, temporary / "weights.pt")
        OmegaConf.save(OmegaConf.create(metadata), temporary / "metadata.yaml")
        if path.exists():
            path.rmdir()
        for attempt in range(5):
            try:
                temporary.rename(path)
                break
            except PermissionError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in {5, 32}
                    or attempt == 4
                ):
                    raise
                # A closed freshly written file can still be held briefly by a Windows scanner.
                sleep(0.025 * 2**attempt)


def load_model(path: Path) -> PyTorchModel:
    """Loads the current format and its fixed external feature schema."""
    path = Path(path).resolve()
    if not (path / "metadata.yaml").exists():
        raise ValueError("unsupported artifact layout: metadata.yaml is required")
    metadata = OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"), resolve=True)
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("format_version")) is not int
        or metadata["format_version"] not in {3, 4}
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
            or set(weights) - {"current", "best", "optimizer", "rng"}
        ):
            raise ValueError("invalid artifact weight container")
        _validate_tensor_payload(weights)
        if ("rng" in weights) != ("optimizer" in weights):
            raise ValueError("optimizer and RNG payload must be present together")
        for name in ("optimizer", "rng"):
            if name in weights and not isinstance(weights[name], Mapping):
                raise ValueError(f"invalid {name} state")
        model.network.load_state_dict(weights["current"])
        model.resolved_config = metadata["resolved_config"]
        if not isinstance(model.resolved_config, dict):
            raise ValueError("invalid resolved configuration")
    except (OSError, EOFError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError("incompatible model architecture, metadata or weights") from error
    model.network.eval()
    model.fitted = True
    model._artifact_origin = path
    model.selected_epoch = metadata.get("selected_epoch")
    payload = metadata.get("training_state")
    if payload is not None:
        if metadata["format_version"] == 4 and any(
            name in metadata for name in ("history", "train_history", "validation_history")
        ):
            raise ValueError("checkpoint histories must belong only to training_state")
        state = training.TrainingState.from_dict(payload)
        best = weights.get("best")
        if (state.best_epoch is None) != (best is None):
            raise ValueError("best weights must match best validation state")
        if best is not None:
            validate_best_weights(model, best)
        model._resume_state = state
        model._resume_best_weights = best
        model._checkpoint_origin = path
        model._resume_architecture = deepcopy(model.architecture)
        model._resume_payload = (
            {name: weights[name] for name in ("optimizer", "rng") if name in weights}
            if "optimizer" in weights
            else None
        )
        histories = state.to_dict()
        model.stage_id = getattr(state, "stage_id", "legacy")
        model.provenance = deepcopy(getattr(state, "provenance", {}))
    else:
        if "optimizer" in weights or "rng" in weights:
            raise ValueError("training payload requires a matching training state")
        histories = metadata
        model.stage_id = metadata.get("stage_id", "legacy")
        model.provenance = deepcopy(metadata.get("provenance", {}))
    try:
        for name in ("history", "train_history", "validation_history"):
            records = histories.get(name, [])
            if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
                raise ValueError(f"invalid {name}")
            copied = deepcopy(records)
            setattr(
                model,
                name,
                [training.EpochRecord(**record) for record in copied]
                if name == "history"
                else copied,
            )
        json.dumps(
            {
                name: histories.get(name, [])
                for name in ("history", "train_history", "validation_history")
            },
            allow_nan=False,
        )
    except (TypeError, OverflowError) as error:
        raise ValueError("invalid artifact histories") from error
    return model


def _validate_tensor_payload(value) -> None:
    """Rejects nonfinite tensors and objects unsafe for weights-only loading."""
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite artifact tensor")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if type(key) not in (str, int):
                raise ValueError("invalid artifact payload key")
            _validate_tensor_payload(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_tensor_payload(item)
    elif type(value) is float:
        if not isfinite(value):
            raise ValueError("nonfinite artifact scalar")
    elif value is not None and type(value) not in (str, int, bool):
        raise ValueError("unsupported artifact payload value")


def _cpu_payload(value):
    """Copies nested optimizer and rank RNG tensors to portable CPU storage."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _cpu_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_payload(item) for item in value)
    return value


def validate_best_weights(model, weights: Mapping[str, torch.Tensor]) -> None:
    candidate = deepcopy(model.network).cpu()
    try:
        candidate.load_state_dict(weights)
        if not all(torch.isfinite(value).all() for value in candidate.state_dict().values()):
            raise ValueError("nonfinite best model weights")
    except (RuntimeError, TypeError, KeyError, AttributeError) as error:
        raise ValueError("incompatible best model weights") from error

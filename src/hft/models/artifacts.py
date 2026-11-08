"""Atomic two-file artifacts for registered PyTorch models."""

import json
import os
import pickle
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import sleep

import torch
from omegaconf import OmegaConf

from hft.models import training
from hft.models.base import BaseModel, PyTorchModel
from hft.utils import TARGET_COLUMNS


def save_model(
    model: BaseModel,
    path: Path,
    *,
    training_state: training.TrainingState | None = None,
    training_payload: Mapping | None = None,
    resume_payload: Mapping | None = None,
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
    from .boosting import XGBoostModel
    from .gru import PretrainedGRUModel

    if isinstance(model, PretrainedGRUModel):
        if any(
            value is not None
            for value in (training_state, training_payload, resume_payload, best_weights)
        ):
            raise ValueError("frozen ONNX does not accept checkpoint state")
        return _save_pretrained_gru(model, path)
    if isinstance(model, XGBoostModel):
        if any(
            value is not None
            for value in (training_state, training_payload, resume_payload, best_weights)
        ):
            raise ValueError("boosting does not accept PyTorch checkpoint state")
        return _save_boosting(model, path)
    if PyTorchModel.registry.get(model.model_kind) is not type(model):
        raise ValueError("model kind must identify its registered class")
    if resume_payload is not None:
        if training_payload is not None or training_state is None:
            raise ValueError("legacy resume payload requires a checkpoint without current payload")
        if (
            training_state.format_version != 3
            or training_state.continuation_mode != "restore_optimizer"
            or training_state.next_batch_index != 0
            or training_state.next_epoch < 2
        ):
            raise ValueError("legacy resume payload requires an AK epoch checkpoint")
        resume_payload = training._validate_resume_payload(resume_payload, model.network)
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
    if resume_payload is not None:
        weights["resume"] = resume_payload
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


def load_model(path: Path) -> BaseModel:
    """Loads the current format and its fixed external feature schema."""
    path = Path(path).resolve()
    if not (path / "metadata.yaml").exists():
        raise ValueError("unsupported artifact layout: metadata.yaml is required")
    metadata = OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"), resolve=True)
    if isinstance(metadata, dict) and metadata.get("format_version") == 7:
        return _load_pretrained_gru(path, metadata)
    if isinstance(metadata, dict) and (
        metadata.get("kind") == "boosting" or metadata.get("format_version") == 5
    ):
        return _load_boosting(path, metadata)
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
            or set(weights) - {"current", "best", "optimizer", "rng", "resume"}
        ):
            raise ValueError("invalid artifact weight container")
        _validate_tensor_payload(weights)
        if ("rng" in weights) != ("optimizer" in weights):
            raise ValueError("optimizer and RNG payload must be present together")
        if "resume" in weights and "optimizer" in weights:
            raise ValueError("legacy and current optimizer payloads cannot coexist")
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
        if (
            metadata["format_version"] == 4
            and "resume" not in weights
            and any(name in metadata for name in ("history", "train_history", "validation_history"))
        ):
            raise ValueError("checkpoint histories must belong only to training_state")
        state = training.TrainingState.from_dict(payload)
        if "resume" in weights and (
            metadata["format_version"] != 4
            or state.format_version != 3
            or state.continuation_mode != "restore_optimizer"
            or state.next_batch_index != 0
            or state.next_epoch < 2
        ):
            raise ValueError("legacy resume payload requires an AK epoch checkpoint")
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
            training._validate_resume_payload(weights["resume"], model.network)
            if "resume" in weights
            else (
                {name: weights[name] for name in ("optimizer", "rng") if name in weights}
                if "optimizer" in weights
                else None
            )
        )
        histories = state.to_dict()
        model.stage_id = getattr(state, "stage_id", "legacy")
        model.provenance = deepcopy(getattr(state, "provenance", {}))
    else:
        if "optimizer" in weights or "rng" in weights or "resume" in weights:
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


# Registry and additional AK model formats.
REGISTRY_MAX_BYTES = 100 * 1024 * 1024


def _registry_id(value: str) -> str:
    import re

    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
        raise ValueError("IDs must contain lowercase letters, digits and single hyphens")
    return value


def _registry_text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _registry_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


def _registry_hash(path: Path) -> str:
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _registry_core_hash(metadata: dict) -> str:
    import hashlib

    core = {key: value for key, value in metadata.items() if key != "registry"}
    return hashlib.sha256(
        json.dumps(core, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()


def _registry_file(path: Path) -> Path:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError(f"symlink is not permitted: {path}")
    if not path.is_file():
        raise ValueError(f"required file is missing: {path}")
    if path.stat().st_size >= REGISTRY_MAX_BYTES:
        raise ValueError(f"file must be smaller than 100 MiB: {path}")
    return path


def _registry_model_dir(root: Path, instance_id: str) -> Path:
    path = Path(root).absolute() / "models" / _registry_id(instance_id)
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError(f"symlink is not permitted: {path}")
    return path


def _registry_preset(model_ref: str, kind: str) -> None:
    import re

    from hydra import compose, initialize_config_dir
    from hydra.utils import get_object

    if not isinstance(model_ref, str) or not re.fullmatch(
        r"models/[a-z0-9_]+/[a-z0-9_-]+", model_ref
    ):
        raise ValueError("model_ref must name an existing models/<family>/<version> preset")
    _, family, version = model_ref.split("/")
    config_root = Path(__file__).parents[1] / "configs"
    if not (config_root / f"{model_ref}.yaml").is_file():
        raise ValueError(f"unknown model preset: {model_ref}")
    with initialize_config_dir(version_base="1.3", config_dir=str(config_root)):
        config = compose(
            config_name="workflow",
            overrides=[f"models/gru@model={version}"]
            if family == "gru"
            else ["~models/gru@model", f"+models/{family}@model={version}"],
        )
    model_type = get_object(config.model._target_)
    if getattr(model_type, "model_kind", None) != kind or family != kind:
        raise ValueError("artifact family does not match preset family")


def _registry_evaluation(value: dict, *, default_author: str | None = None) -> dict:
    from math import isfinite

    if not isinstance(value, dict):
        raise ValueError("evaluation must be a mapping")
    permitted = {
        "evaluation_id",
        "source",
        "score",
        "t0",
        "t1",
        "execution_seconds",
        "peak_ram_mb",
        "protocol",
        "dataset",
        "environment",
        "timing_scope",
        "author",
        "measured_at",
        "note",
        "external_reference",
        "submission_id",
        "measurement_origin",
        "metric_origins",
        "source_report",
    }
    if set(value) - permitted:
        raise ValueError(f"unknown evaluation fields: {sorted(set(value) - permitted)}")
    result = dict(value)
    _registry_id(result.get("evaluation_id"))
    source = result.get("source")
    if source not in {"local", "test_system"}:
        raise ValueError("evaluation source must be local or test_system")
    metrics = ("score", "t0", "t1", "execution_seconds", "peak_ram_mb")
    for field in metrics:
        number = result.get(field)
        if number is not None:
            lower, upper = (-1, 1) if field in {"score", "t0", "t1"} else (0, float("inf"))
            if (
                type(number) not in (int, float)
                or not isfinite(number)
                or not lower <= number <= upper
            ):
                raise ValueError(f"invalid {field}")
        result[field] = number
    if all(result[field] is None for field in metrics):
        raise ValueError("evaluation requires at least one measurement")
    if source == "local":
        if result["score"] is None:
            raise ValueError("local evaluation requires score")
        _registry_text(result.get("protocol"), "protocol")
        _registry_text(result.get("dataset"), "dataset")
    else:
        result.setdefault("protocol", "competition-test")
    result.setdefault(
        "timing_scope", "evaluation_total" if source == "local" else "test_system_reported"
    )
    if result["timing_scope"] not in {
        "evaluation_total",
        "inference_total",
        "test_system_reported",
    }:
        raise ValueError("unknown timing_scope")
    if source == "test_system" and result["timing_scope"] != "test_system_reported":
        raise ValueError("test-system results require test_system_reported timing scope")
    result.setdefault("author", default_author)
    _registry_text(result["author"], "author")
    result.setdefault("measurement_origin", "user_reported")
    if result["measurement_origin"] not in {"user_reported", "imported_report", "mixed"}:
        raise ValueError("unknown measurement origin")
    origins = result.get("metric_origins", {})
    if not isinstance(origins, dict) or set(origins) - set(metrics):
        raise ValueError("metric_origins must map metric names to their source")
    default_origin = result["measurement_origin"]
    normalized_origins = {}
    for field in metrics:
        if result[field] is None:
            continue
        origin = origins.get(field, default_origin)
        if origin not in {"user_reported", "imported_report"}:
            raise ValueError(f"missing or invalid origin for {field}")
        normalized_origins[field] = origin
    result["metric_origins"] = normalized_origins
    unique_origins = set(normalized_origins.values())
    result["measurement_origin"] = (
        next(iter(unique_origins)) if len(unique_origins) == 1 else "mixed"
    )
    for key in (
        "protocol",
        "dataset",
        "environment",
        "measured_at",
        "note",
        "external_reference",
        "source_report",
    ):
        if key in result and result[key] is not None:
            _registry_text(result[key], key)
    if result.get("submission_id") is not None:
        _registry_id(result["submission_id"])
    json.dumps(result, allow_nan=False)
    return result


def _registry_write_metadata(path: Path, metadata: dict) -> None:
    import os

    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".yaml", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        OmegaConf.save(OmegaConf.create(metadata), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def registry_lock(root: Path):
    """Serializes registry mutations; a stale lock is never silently removed."""
    import os

    root = Path(root).absolute()
    _registry_model_dir(root, "path-check")
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".registry.lock"
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ValueError(f"registry is locked: {lock}; check for an active writer") from error
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


def _registry_training_summary(value: dict) -> dict:
    """Validates reported training facts independently of artifact configuration."""
    allowed = {"batches", "epochs", "rows", "dataset", "note", "author", "recorded_at"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("invalid training summary fields")
    for key in ("batches", "epochs", "rows"):
        count = value.get(key)
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f"training {key} must be a nonnegative integer")
    for key in ("dataset", "note", "author", "recorded_at"):
        if value.get(key) is not None:
            _registry_text(value[key], f"training {key}")
    if not any(value.get(key) is not None for key in allowed - {"author", "recorded_at"}):
        raise ValueError("training summary requires at least one fact")
    return dict(value)


def record_training_summary(root: Path, instance_id: str, summary: dict, *, author: str) -> dict:
    """Adds or updates known training facts without changing weights or evaluations.

    Args:
        root: Registry directory.
        instance_id: Existing trained instance ID.
        summary: Known batches, completed epochs, rows, dataset or explanatory note.
        author: Person recording these facts.

    Returns:
        Updated instance metadata.

    Raises:
        ValueError: The instance, fields or values are invalid.
    """
    _registry_text(author, "author")
    if set(summary) - {"batches", "epochs", "rows", "dataset", "note"}:
        raise ValueError("invalid training summary fields")
    _registry_training_summary(summary)
    with registry_lock(root):
        metadata = next(
            (r for r in read_registry(root) if r["registry"]["instance_id"] == instance_id), None
        )
        if metadata is None:
            raise ValueError(f"unknown model instance: {instance_id}")
        previous = metadata["registry"].get("training_summary", {})
        updated = _registry_training_summary(dict(previous, **summary, author=author))
        if updated != previous:
            updated["recorded_at"] = _registry_now()
            metadata["registry"]["training_summary"] = updated
            _registry_write_metadata(
                _registry_model_dir(root, instance_id) / "metadata.yaml", metadata
            )
        return metadata


def read_registry(root: Path) -> list[dict]:
    """Reads records and validates artifact identity, measurements and submissions.

    Args:
        root: Registry directory containing models/<instance_id>.

    Returns:
        Artifact metadata dictionaries, ordered by instance ID.

    Raises:
        ValueError: A record, checksum, preset or referenced file is invalid.
    """
    root = Path(root).absolute()
    models = _registry_model_dir(root, "path-check").parent
    if not models.exists():
        return []
    records, identities = [], set()
    for path in sorted(models.iterdir()):
        _registry_id(path.name)
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"invalid model directory: {path}")
        metadata_path = _registry_file(path / "metadata.yaml")
        try:
            metadata = OmegaConf.to_container(OmegaConf.load(metadata_path), resolve=True)
            registry = metadata["registry"]
            artifact_type = registry.get("artifact_type", "pytorch")
            if artifact_type == "submission_zip":
                primary = _registry_id(registry["primary_submission_id"])
                info = _registry_submission_info(path / "submissions" / f"{primary}.zip")
                weights_hash, weights_bytes = info["weights_sha256"], info["weights_bytes"]
                if metadata["deployment"] != info["deployment"]:
                    raise ValueError("deployment does not match stored submission")
                if metadata["submission_sha256"] != info["archive_sha256"]:
                    raise ValueError("submission checksum mismatch")
                if metadata["kind"] != info["kind"]:
                    raise ValueError("submission family mismatch")
                if not any(s["submission_id"] == primary for s in registry["submissions"]):
                    raise ValueError("primary submission is missing from registry")
            elif artifact_type in {"pytorch", "xgboost", "onnx"}:
                if (artifact_type == "xgboost") != (metadata.get("kind") == "boosting"):
                    raise ValueError("registry artifact type does not match model kind")
                if (artifact_type == "onnx") != (metadata.get("engine") == "onnxruntime"):
                    raise ValueError("registry artifact type does not match engine")
                weights = _registry_file(path / _artifact_weights(metadata))
                weights_hash, weights_bytes = _registry_hash(weights), weights.stat().st_size
            else:
                raise ValueError("unsupported registry artifact type")
            if registry["schema_version"] != 1 or registry["instance_id"] != path.name:
                raise ValueError("unsupported registry schema or instance ID")
            _registry_text(registry["label"], "label")
            _registry_text(registry["author"], "author")
            if "training_summary" in registry:
                _registry_training_summary(registry["training_summary"])
            if registry["weights_sha256"] != weights_hash:
                raise ValueError(f"weights checksum mismatch: {path.name}")
            if registry["weights_bytes"] != weights_bytes:
                raise ValueError(f"weights size mismatch: {path.name}")
            if registry["artifact_sha256"] != _registry_core_hash(metadata):
                raise ValueError(f"metadata checksum mismatch: {path.name}")
            _registry_preset(registry["model_ref"], metadata["kind"])
            identity = (registry["weights_sha256"], registry["artifact_sha256"])
            if identity in identities:
                raise ValueError("artifact already registered under another ID")
            identities.add(identity)
            submissions = set()
            for item in registry["submissions"]:
                sid = _registry_id(item["submission_id"])
                if sid in submissions:
                    raise ValueError("duplicate submission ID")
                submissions.add(sid)
                file = _registry_file(path / "submissions" / f"{sid}.zip")
                if _registry_hash(file) != item["sha256"] or file.stat().st_size != item["bytes"]:
                    raise ValueError("submission checksum mismatch")
            evaluations = registry["evaluations"]
            ids = set()
            for item in evaluations:
                eid = _registry_id(item["evaluation_id"])
                if eid in ids or not item["revisions"]:
                    raise ValueError("duplicate evaluation ID or empty revisions")
                ids.add(eid)
                for revision in item["revisions"]:
                    value = {
                        k: v for k, v in revision.items() if k not in {"recorded_at", "reason"}
                    }
                    _registry_evaluation(value)
                    if value["evaluation_id"] != eid:
                        raise ValueError("evaluation ID mismatch")
                    if value.get("submission_id") and value["submission_id"] not in submissions:
                        raise ValueError("unknown submission ID")
            if not evaluations:
                raise ValueError("registered models require an evaluation")
            if artifact_type in {"pytorch", "xgboost", "onnx"}:
                loaded = load_model(path)
                if artifact_type == "pytorch" and not all(
                    torch.isfinite(v).all() for v in loaded.network.state_dict().values()
                ):
                    raise ValueError("nonfinite model weights")
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"invalid registry metadata: {path.name}") from error
        records.append(metadata)
    return records


def register_model(
    root: Path,
    source: Path,
    *,
    instance_id: str,
    model_ref: str,
    author: str,
    evaluation: dict,
    label: str | None = None,
    training_commit: str | None = None,
) -> dict:
    """Copies a native model artifact or complete deployment ZIP with an initial evaluation."""
    import shutil

    root, source = Path(root).absolute(), Path(source).absolute()
    if source.is_file():
        return _register_submission_model(
            root,
            source,
            instance_id=instance_id,
            model_ref=model_ref,
            author=author,
            evaluation=evaluation,
            label=label,
            training_commit=training_commit,
        )
    target = _registry_model_dir(root, instance_id)
    _registry_text(author, "author")
    _registry_text(label or instance_id, "label")
    _registry_file(source / "metadata.yaml")
    metadata = OmegaConf.to_container(OmegaConf.load(source / "metadata.yaml"), resolve=True)
    weight_name = _artifact_weights(metadata)
    _registry_file(source / weight_name)
    metadata.pop("registry", None)
    loaded = load_model(source)
    if isinstance(loaded, PyTorchModel) and not all(
        torch.isfinite(v).all() for v in loaded.network.state_dict().values()
    ):
        raise ValueError("nonfinite model weights")
    _registry_preset(model_ref, metadata["kind"])
    initial = _registry_evaluation(evaluation, default_author=author)
    if initial.get("submission_id"):
        raise ValueError("attach a submission before referring to its ID")
    registry = dict(
        schema_version=1,
        instance_id=instance_id,
        label=label or instance_id,
        author=author,
        model_ref=model_ref,
        registered_at=_registry_now(),
        training_commit=training_commit,
        weights_sha256=_registry_hash(source / weight_name),
        weights_bytes=(source / weight_name).stat().st_size,
        artifact_type=(
            "onnx"
            if metadata.get("engine") == "onnxruntime"
            else "xgboost"
            if metadata["kind"] == "boosting"
            else "pytorch"
        ),
        source_metadata_sha256=_registry_hash(source / "metadata.yaml"),
        artifact_sha256=_registry_core_hash(metadata),
        submissions=[],
        evaluations=[
            dict(
                evaluation_id=initial["evaluation_id"],
                revisions=[
                    dict(initial, recorded_at=_registry_now(), reason="initial registration")
                ],
            )
        ],
    )
    with registry_lock(root):
        records = read_registry(root)
        for record in records:
            other = record["registry"]
            if other["instance_id"] == instance_id:
                same = all(
                    other[key] == registry[key]
                    for key in (
                        "model_ref",
                        "weights_sha256",
                        "artifact_sha256",
                        "author",
                        "label",
                        "training_commit",
                    )
                )
                first = other["evaluations"][0]["revisions"][0]
                if same and initial == {
                    k: v for k, v in first.items() if k not in {"recorded_at", "reason"}
                }:
                    return record
                raise ValueError("instance ID already exists with different content")
            if (other["weights_sha256"], other["artifact_sha256"]) == (
                registry["weights_sha256"],
                registry["artifact_sha256"],
            ):
                raise ValueError(f"artifact already registered: {other['instance_id']}")
        metadata["registry"] = registry
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".register-") as staging:
            temporary = Path(staging) / "artifact"
            temporary.mkdir()
            shutil.copyfile(source / weight_name, temporary / weight_name)
            OmegaConf.save(OmegaConf.create(metadata), temporary / "metadata.yaml")
            if _registry_hash(temporary / weight_name) != registry["weights_sha256"]:
                raise ValueError("source weights changed while copying")
            load_model(temporary)
            temporary.rename(target)
    return metadata


def record_evaluation(
    root: Path,
    instance_id: str,
    evaluation: dict,
    *,
    mode: str = "add",
    reason: str | None = None,
) -> dict:
    """Appends a result or a revision; supplements cannot overwrite existing observations."""
    if mode not in {"add", "supplement", "correct"}:
        raise ValueError("mode must be add, supplement or correct")
    path = _registry_model_dir(root, instance_id)
    with registry_lock(root):
        records = read_registry(root)
        metadata = next((r for r in records if r["registry"]["instance_id"] == instance_id), None)
        if metadata is None:
            raise ValueError(f"unknown model instance: {instance_id}")
        registry = metadata["registry"]
        eid = _registry_id(evaluation.get("evaluation_id"))
        existing = next((e for e in registry["evaluations"] if e["evaluation_id"] == eid), None)
        latest = (
            {}
            if existing is None
            else {
                k: v
                for k, v in existing["revisions"][-1].items()
                if k not in {"recorded_at", "reason"}
            }
        )
        if existing is None and mode != "add":
            raise ValueError("cannot revise an unknown evaluation")
        if mode == "add":
            value = _registry_evaluation(evaluation, default_author=registry["author"])
        else:
            if set(evaluation) & {"source", "protocol", "dataset", "environment", "timing_scope"}:
                for key in ("source", "protocol", "dataset", "environment", "timing_scope"):
                    if (
                        key in evaluation
                        and latest.get(key) is not None
                        and latest.get(key) != evaluation[key]
                    ):
                        raise ValueError(
                            "changed protocol or environment requires a new evaluation ID"
                        )
            if mode == "supplement" and any(
                latest.get(key) is not None and latest.get(key) != value
                for key, value in evaluation.items()
                if key not in {"evaluation_id", "author"}
                and not (
                    key == "note"
                    and isinstance(value, str)
                    and value.startswith(str(latest.get("note", "")) + " ")
                )
            ):
                raise ValueError("supplement cannot overwrite values; use explicit correction")
            combined = dict(latest, **evaluation)
            origins = dict(latest.get("metric_origins", {}))
            for metric in ("score", "t0", "t1", "execution_seconds", "peak_ram_mb"):
                if metric in evaluation and evaluation[metric] != latest.get(metric):
                    origins[metric] = evaluation.get("metric_origins", {}).get(
                        metric, evaluation.get("measurement_origin", "user_reported")
                    )
            combined["metric_origins"] = origins
            value = _registry_evaluation(combined)
        if existing and value == latest:
            return metadata
        if existing and mode == "add":
            raise ValueError("evaluation exists; use supplement or explicit correction")
        if existing:
            _registry_text(reason, "revision reason")
        if value.get("submission_id") not in {
            None,
            *[s["submission_id"] for s in registry["submissions"]],
        }:
            raise ValueError("unknown submission ID")
        if existing is None:
            existing = dict(evaluation_id=eid, revisions=[])
            registry["evaluations"].append(existing)
        existing["revisions"].append(dict(value, recorded_at=_registry_now(), reason=reason))
        _registry_write_metadata(path / "metadata.yaml", metadata)
        return metadata


def attach_submission(
    root: Path,
    instance_id: str,
    source: Path,
    *,
    submission_id: str,
    author: str,
) -> dict:
    """Stores an exact ZIP, attributed to the user asserting its artifact association."""
    import shutil
    import zipfile

    path = _registry_model_dir(root, instance_id)
    _registry_id(submission_id)
    _registry_text(author, "author")
    source = _registry_file(Path(source).absolute())
    if not zipfile.is_zipfile(source):
        raise ValueError("submission must be a ZIP file")
    checksum = _registry_hash(source)
    with registry_lock(root):
        records = read_registry(root)
        metadata = next((r for r in records if r["registry"]["instance_id"] == instance_id), None)
        if metadata is None:
            raise ValueError(f"unknown model instance: {instance_id}")
        submissions = metadata["registry"]["submissions"]
        existing = next((s for s in submissions if s["submission_id"] == submission_id), None)
        if existing:
            if existing["sha256"] == checksum:
                return metadata
            raise ValueError("submission ID already exists with different content")
        destination = path / "submissions" / f"{submission_id}.zip"
        if any(parent.is_symlink() for parent in (destination, *destination.parents)):
            raise ValueError("symlink is not permitted in submission path")
        if destination.exists():
            # Recover a writer interrupted after ZIP publication but before metadata.
            if _registry_hash(_registry_file(destination)) != checksum:
                raise ValueError("submission file already exists with different content")
        destination.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            if _registry_hash(temporary) != checksum:
                raise ValueError("submission changed while copying")
            if not destination.exists():
                temporary.rename(destination)
        finally:
            temporary.unlink(missing_ok=True)
        submissions.append(
            dict(
                submission_id=submission_id,
                sha256=checksum,
                bytes=destination.stat().st_size,
                author=author,
                recorded_at=_registry_now(),
                association="user_reported",
            )
        )
        _registry_write_metadata(path / "metadata.yaml", metadata)
        return metadata


def validate_report_artifact(root: Path, instance_id: str, source: Path) -> None:
    """Checks an evaluator report's artifact against the registered immutable identity."""
    source = Path(source).absolute()
    records = read_registry(root)
    record = next((r for r in records if r["registry"]["instance_id"] == instance_id), None)
    if record is None:
        raise ValueError(f"unknown model instance: {instance_id}")
    try:
        metadata_path = _registry_file(source / "metadata.yaml")
        metadata = OmegaConf.to_container(OmegaConf.load(metadata_path), resolve=True)
        weights = _registry_file(source / _artifact_weights(metadata))
        matches = (
            _registry_hash(weights) == record["registry"]["weights_sha256"]
            and _registry_core_hash(metadata) == record["registry"]["artifact_sha256"]
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"report artifact cannot be checked: {source}") from error
    if not matches:
        raise ValueError("report artifact does not match registered model weights and metadata")


def _registry_submission_info(source: Path) -> dict:
    """Inspects bounded ZIP contents and ONNX signatures without executing solution.py."""
    import ast
    import hashlib
    import zipfile

    import onnx
    import onnxruntime as ort

    from hft.utils import FEATURE_COLUMNS

    _registry_file(source)
    required = {"solution.py", "model.onnx", "deployment.json"}
    try:
        with zipfile.ZipFile(source) as archive:
            members = archive.infolist()
            if len(members) != 3 or {m.filename for m in members} != required:
                raise ValueError(
                    "required submission members: solution.py, model.onnx, deployment.json"
                )
            if any(m.file_size >= REGISTRY_MAX_BYTES or m.flag_bits & 1 for m in members):
                raise ValueError("submission members must be unencrypted and smaller than 100 MiB")
            deployment_bytes = archive.read("deployment.json")
            deployment = json.loads(deployment_bytes)
            code = ast.parse(archive.read("solution.py").decode("utf-8-sig"))
            model_bytes = archive.read("model.onnx")
        classes = [
            n for n in code.body if isinstance(n, ast.ClassDef) and n.name == "PredictionModel"
        ]
        if not classes or not any(
            isinstance(n, ast.FunctionDef) and n.name == "predict" for n in classes[0].body
        ):
            raise ValueError("solution.py must define PredictionModel.predict")
        version = deployment.get("format_version")
        width = deployment.get("input_size")
        if type(width) is not int or width <= 0 or type(version) is not int:
            raise ValueError("invalid deployment schema")
        if version == 2:
            kind = "gru"
            layers, hidden = deployment.get("num_layers"), deployment.get("hidden_size")
            if any(type(v) is not int or v <= 0 for v in (layers, hidden)):
                raise ValueError("invalid GRU deployment state")
            specs = [
                dict(
                    input="hidden", output="next_hidden", shape=[layers, 1, hidden], dtype="float32"
                )
            ]
        elif version == 7:
            from .gru import pretrained_gru_states, validate_affine_calibration

            kind = "gru"
            specs = pretrained_gru_states()
            if (
                deployment.get("kind") != "gru"
                or deployment.get("engine") != "onnxruntime"
                or deployment.get("model_ref") != "models/gru/v3"
                or width != 112
                or deployment.get("feature_columns") != list(FEATURE_COLUMNS)
                or deployment.get("states") != specs
                or hashlib.sha256(model_bytes).hexdigest() != deployment.get("source_sha256")
            ):
                raise ValueError("invalid pretrained GRU deployment schema or checksum")
            validate_affine_calibration(deployment.get("calibration"))
        elif version in (5, 6) and deployment.get("kind") == "boosting":
            from .boosting import (
                A192FeatureState,
                BoostingFeatureState,
                _parameter_hash,
                _schema_hash,
                boosting_feature_names,
            )

            kind = "boosting"
            names = deployment.get("feature_names")
            recipe = deployment.get("feature_recipe") if version == 6 else "a192-v1"
            expected_names = boosting_feature_names(recipe)
            if (
                width != 112
                or deployment.get("feature_columns") != list(FEATURE_COLUMNS)
                or deployment.get("engine") != "xgboost_onnx"
                or not isinstance(names, list)
                or tuple(names) != expected_names
                or deployment.get("feature_schema_sha256") != _schema_hash(names)
            ):
                raise ValueError("invalid boosting deployment schema")
            if version == 5:
                A192FeatureState(names)
            else:
                if recipe == "a192-v1":
                    raise ValueError("extended deployment requires extended recipe")
                state = BoostingFeatureState(recipe, names, deployment.get("feature_parameters"))
                if deployment.get("feature_parameters_sha256") != _parameter_hash(state.parameters):
                    raise ValueError("invalid feature parameter hash")
            specs = []
        elif version in {3, 4} and deployment.get("kind") == "deeplob":
            kind = "deeplob"
            if width != 112 or deployment.get("feature_columns") != list(FEATURE_COLUMNS):
                raise ValueError("invalid DeepLOB deployment feature schema")
            specs = deployment.get("states")
            if not isinstance(specs, list) or len(specs) < 5 or (version == 3 and len(specs) != 23):
                raise ValueError("invalid DeepLOB deployment states")
            for i, spec in enumerate(specs):
                if spec.get("input") != f"state_{i}" or spec.get("output") != f"next_state_{i}":
                    raise ValueError("invalid DeepLOB state names")
        else:
            raise ValueError("unsupported deployment format")
        graph = onnx.load_model_from_string(model_bytes)
        onnx.checker.check_model(graph)
        if kind == "boosting":
            from onnx import AttributeProto, numpy_helper

            for node in graph.graph.node:
                for attribute in node.attribute:
                    if attribute.type == AttributeProto.FLOAT:
                        values = [attribute.f]
                    elif attribute.type == AttributeProto.FLOATS:
                        values = attribute.floats
                    elif attribute.type == AttributeProto.TENSOR:
                        values = numpy_helper.to_array(attribute.t).flat
                    elif attribute.type == AttributeProto.TENSORS:
                        values = (
                            v
                            for tensor in attribute.tensors
                            for v in numpy_helper.to_array(tensor).flat
                        )
                    else:
                        continue
                    if not all(isfinite(float(value)) for value in values):
                        raise ValueError("boosting ONNX attributes must be finite")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = {v.name: v for v in session.get_inputs()}
        outputs = {v.name: v for v in session.get_outputs()}
        if set(inputs) != {"features", *(s["input"] for s in specs)} or set(outputs) != {
            "prediction",
            *(s["output"] for s in specs),
        }:
            raise ValueError("ONNX input/output names do not match deployment")
        if inputs["features"].shape != (
            ["N", len(names)] if kind == "boosting" else [1, 1, width]
        ) or outputs["prediction"].shape != (["N", 2] if kind == "boosting" else [1, 1, 2]):
            raise ValueError("ONNX feature or prediction shape does not match deployment")
        if (
            inputs["features"].type != "tensor(float)"
            or outputs["prediction"].type != "tensor(float)"
        ):
            raise ValueError("ONNX must use float32 features and predictions")
        for spec in specs:
            shape = spec.get("shape")
            if (
                not isinstance(shape, list)
                or not shape
                or any(type(v) is not int or v <= 0 for v in shape)
            ):
                raise ValueError("invalid deployment state shape")
            if spec.get("dtype") != "float32":
                raise ValueError("deployment states must use float32")
            for tensor in (inputs[spec["input"]], outputs[spec["output"]]):
                if tensor.shape != shape or tensor.type != "tensor(float)":
                    raise ValueError("ONNX state signature differs from deployment")
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        SyntaxError,
        UnicodeError,
        zipfile.BadZipFile,
        RuntimeError,
    ) as error:
        raise ValueError(f"invalid submission: {error}") from error
    except Exception as error:
        # ONNX/ORT expose several native exception classes unrelated to ValueError.
        raise ValueError(f"invalid ONNX submission: {error}") from error
    return dict(
        kind=kind,
        deployment=deployment,
        weights_sha256=hashlib.sha256(model_bytes).hexdigest(),
        weights_bytes=len(model_bytes),
        archive_sha256=_registry_hash(source),
        deployment_sha256=hashlib.sha256(deployment_bytes).hexdigest(),
    )


def _register_submission_model(
    root: Path,
    source: Path,
    *,
    instance_id: str,
    model_ref: str,
    author: str,
    evaluation: dict,
    label: str | None,
    training_commit: str | None,
) -> dict:
    import shutil

    target = _registry_model_dir(root, instance_id)
    _registry_text(author, "author")
    _registry_text(label or instance_id, "label")
    info = _registry_submission_info(source)
    _registry_preset(model_ref, info["kind"])
    primary = "submission-001"
    initial = _registry_evaluation(evaluation, default_author=author)
    if initial.get("submission_id") not in {None, primary}:
        raise ValueError("initial result must refer to submission-001")
    initial["submission_id"] = primary
    metadata = dict(
        format_version="submission-1",
        kind=info["kind"],
        deployment=info["deployment"],
        architecture=dict(
            format="onnx",
            input_size=info["deployment"]["input_size"],
            deployment_format=info["deployment"]["format_version"],
        ),
        input_schema=dict(
            input_size=info["deployment"]["input_size"],
            feature_columns=info["deployment"].get("feature_columns"),
        ),
        resolved_config=None,
        submission_sha256=info["archive_sha256"],
    )
    registry = dict(
        schema_version=1,
        artifact_type="submission_zip",
        primary_submission_id=primary,
        instance_id=instance_id,
        label=label or instance_id,
        author=author,
        model_ref=model_ref,
        registered_at=_registry_now(),
        training_commit=training_commit,
        weights_sha256=info["weights_sha256"],
        weights_bytes=info["weights_bytes"],
        source_metadata_sha256=info["deployment_sha256"],
        artifact_sha256=_registry_core_hash(metadata),
        submissions=[
            dict(
                submission_id=primary,
                sha256=info["archive_sha256"],
                bytes=source.stat().st_size,
                author=author,
                recorded_at=_registry_now(),
                association="user_reported",
            )
        ],
        evaluations=[
            dict(
                evaluation_id=initial["evaluation_id"],
                revisions=[
                    dict(
                        initial,
                        recorded_at=_registry_now(),
                        reason="initial submission registration",
                    )
                ],
            )
        ],
    )
    metadata["registry"] = registry
    with registry_lock(root):
        for record in read_registry(root):
            other = record["registry"]
            if other["instance_id"] == instance_id:
                same = all(
                    other.get(key) == registry[key]
                    for key in (
                        "artifact_type",
                        "model_ref",
                        "weights_sha256",
                        "artifact_sha256",
                        "author",
                        "label",
                        "training_commit",
                    )
                )
                first = other["evaluations"][0]["revisions"][0]
                if same and initial == {
                    k: v for k, v in first.items() if k not in {"recorded_at", "reason"}
                }:
                    return record
                raise ValueError("instance ID already exists with different content")
            if (other["weights_sha256"], other["artifact_sha256"]) == (
                registry["weights_sha256"],
                registry["artifact_sha256"],
            ):
                raise ValueError(f"artifact already registered: {other['instance_id']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".register-") as staging:
            temporary = Path(staging) / "artifact"
            (temporary / "submissions").mkdir(parents=True)
            archive_path = temporary / "submissions" / f"{primary}.zip"
            shutil.copyfile(source, archive_path)
            if _registry_hash(archive_path) != info["archive_sha256"]:
                raise ValueError("source submission changed while copying")
            OmegaConf.save(OmegaConf.create(metadata), temporary / "metadata.yaml")
            temporary.rename(target)
    return metadata


def _artifact_weights(metadata: dict) -> str:
    """Resolve only known artifact layouts, never arbitrary metadata paths."""
    if metadata.get("format_version") == 7:
        if (
            metadata.get("engine") != "onnxruntime"
            or metadata.get("kind") != "gru"
            or metadata.get("weights") != "weights.onnx"
        ):
            raise ValueError("invalid ONNX artifact layout")
        return "weights.onnx"
    if metadata.get("kind") == "boosting":
        if (
            metadata.get("format_version") not in (5, 6)
            or metadata.get("engine") != "xgboost"
            or metadata.get("weights") != "weights.json"
        ):
            raise ValueError("invalid boosting artifact layout")
        return "weights.json"
    if metadata.get("format_version") not in (3, 4) or metadata.get("weights") != "weights.pt":
        raise ValueError("invalid PyTorch artifact layout")
    return "weights.pt"


def _validate_boosting_metadata(metadata):
    from hft.utils import FEATURE_COLUMNS

    from .boosting import BoostingFeatureState, XGBoostModel, _parameter_hash, _schema_hash

    try:
        _artifact_weights(metadata)
        json.dumps(metadata, allow_nan=False)
        if metadata["target_columns"] != list(TARGET_COLUMNS) or metadata["input_schema"] != {
            "input_size": 112,
            "feature_columns": list(FEATURE_COLUMNS),
        }:
            raise ValueError("invalid boosting input/target schema")
        model = XGBoostModel(**metadata["architecture"])
        if metadata["format_version"] == 5:
            if model.feature_recipe != "a192-v1":
                raise ValueError("legacy boosting format requires A-192")
        else:
            if (
                model.feature_recipe == "a192-v1"
                or metadata["feature_recipe"] != model.feature_recipe
            ):
                raise ValueError("invalid feature recipe")
            model.feature_parameters = BoostingFeatureState.validate_parameters(
                model.feature_recipe, metadata["feature_parameters"]
            )
            if metadata["feature_parameters_sha256"] != _parameter_hash(model.feature_parameters):
                raise ValueError("invalid feature parameter hash")
        if metadata["feature_schema_sha256"] != _schema_hash(model.feature_names):
            raise ValueError("invalid internal feature schema hash")
        total, best = metadata["trained_rounds"], metadata["best_round"]
        if type(total) is not int or type(best) is not int or not 1 <= best <= total:
            raise ValueError("invalid boosting round counts")
        if not isinstance(metadata["history"], list) or len(metadata["history"]) != total:
            raise ValueError("invalid boosting history")
        return model
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("invalid boosting artifact metadata") from error


def _save_boosting(model, path):
    from .boosting import _parameter_hash, _schema_hash

    if not model.fitted or model.booster is None:
        raise ValueError("fit or load boosting before saving")
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"artifact already exists: {path}")
    metadata = dict(
        format_version=5 if model.feature_recipe == "a192-v1" else 6,
        kind="boosting",
        engine="xgboost",
        weights="weights.json",
        architecture=model.architecture,
        input_schema=dict(input_size=112, feature_columns=list(model.feature_columns)),
        target_columns=list(TARGET_COLUMNS),
        feature_schema_sha256=_schema_hash(model.feature_names),
        resolved_config=model.resolved_config,
        trained_rounds=model.trained_rounds,
        best_round=model.best_round,
        history=model.history,
        training_state=model.training_state,
        validation=model.validation_report,
    )
    if model.feature_recipe != "a192-v1":
        metadata.update(
            feature_recipe=model.feature_recipe,
            feature_parameters=model.feature_parameters,
            feature_parameters_sha256=_parameter_hash(model.feature_parameters),
        )
    _validate_boosting_metadata(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "artifact"
        temporary.mkdir()
        model.booster.save_model(temporary / "weights.json")
        OmegaConf.save(OmegaConf.create(metadata), temporary / "metadata.yaml")
        _load_boosting(temporary, metadata)
        if path.exists():
            path.rmdir()
        temporary.rename(path)


def _load_boosting(path, metadata):
    from .boosting import _native_library

    model = _validate_boosting_metadata(metadata)
    weights = path / "weights.json"
    if weights.is_symlink() or weights.resolve().parent != path.resolve():
        raise ValueError("invalid boosting weight path")
    xgb = _native_library()
    try:
        raw = json.loads(weights.read_text())
        json.dumps(raw, allow_nan=False)
        learner = raw["learner"]
        if learner.get("feature_names") != list(model.feature_names):
            raise ValueError("native boosting feature schema mismatch")
        if learner["objective"]["name"] != "reg:squarederror":
            raise ValueError("unsupported boosting objective")
        forest = learner["gradient_booster"]
        if forest["name"] != "gbtree" or any(
            int(tree["tree_param"]["size_leaf_vector"]) != 2
            or any(value != 0 for value in tree["split_type"])
            for tree in forest["model"]["trees"]
        ):
            raise ValueError("expected numerical vector-leaf gbtree")
        base = json.loads(learner["learner_model_param"]["base_score"])
        if len(base) != 2 or not all(isfinite(float(v)) for v in base):
            raise ValueError("invalid vector intercept")
        model.booster = xgb.Booster(params={"device": "cpu", "nthread": 1})
        model.booster.load_model(weights)
        if (
            model.booster.num_features() != len(model.feature_names)
            or model.booster.num_boosted_rounds() != metadata["trained_rounds"]
            or int(learner["learner_model_param"]["num_target"]) != 2
        ):
            raise ValueError("native boosting dimensions/rounds mismatch")
    except (OSError, KeyError, TypeError, IndexError, xgb.core.XGBoostError) as error:
        raise ValueError("invalid native boosting weights") from error
    model.booster.set_param({"device": "cpu", "nthread": 1})
    model.fitted = model._loaded = True
    model.best_round = metadata["best_round"]
    model.trained_rounds = metadata["trained_rounds"]
    model.history = deepcopy(metadata["history"])
    model.training_state = deepcopy(metadata["training_state"])
    model.validation_report = deepcopy(metadata.get("validation"))
    model.resolved_config = deepcopy(metadata["resolved_config"])
    return model


def _save_pretrained_gru(model, path):
    import hashlib

    from .gru import pretrained_gru_states, validate_affine_calibration

    if hashlib.sha256(model.onnx_bytes).hexdigest() != model.source_sha256:
        raise ValueError("ONNX source checksum mismatch")
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"artifact already exists: {path}")
    metadata = dict(
        format_version=7,
        kind="gru",
        engine="onnxruntime",
        model_ref=model.model_ref,
        weights="weights.onnx",
        source_sha256=model.source_sha256,
        input_schema=dict(input_size=112, feature_columns=list(model.feature_columns)),
        target_columns=list(TARGET_COLUMNS),
        states=pretrained_gru_states(),
        calibration=validate_affine_calibration(model.calibration),
        provenance=model.provenance,
        resolved_config=model.resolved_config,
        history=[],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "artifact"
        temporary.mkdir()
        (temporary / "weights.onnx").write_bytes(model.onnx_bytes)
        OmegaConf.save(OmegaConf.create(metadata), temporary / "metadata.yaml")
        _load_pretrained_gru(temporary, metadata)
        if path.exists():
            path.rmdir()
        temporary.rename(path)


def _load_pretrained_gru(path, metadata):
    from hft.utils import FEATURE_COLUMNS

    from .gru import PretrainedGRUModel, pretrained_gru_states, validate_affine_calibration

    if (
        type(metadata.get("format_version")) is not int
        or metadata["format_version"] != 7
        or metadata.get("kind") != "gru"
        or metadata.get("engine") != "onnxruntime"
        or metadata.get("model_ref") != "models/gru/v3"
        or metadata.get("weights") != "weights.onnx"
        or metadata.get("target_columns") != list(TARGET_COLUMNS)
        or metadata.get("input_schema")
        != dict(input_size=112, feature_columns=list(FEATURE_COLUMNS))
        or metadata.get("states") != pretrained_gru_states()
    ):
        raise ValueError("invalid pretrained GRU artifact schema")
    calibration = validate_affine_calibration(metadata.get("calibration"))
    weights = _registry_file(Path(path) / "weights.onnx")
    if _registry_hash(weights) != metadata.get("source_sha256"):
        raise ValueError("ONNX source checksum mismatch")
    model = PretrainedGRUModel(weights, calibration=calibration)
    model.provenance = metadata.get("provenance", {})
    model.resolved_config = metadata.get("resolved_config", {})
    return model

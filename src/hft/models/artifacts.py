"""Versioned inference artifacts with explicit supported-model dispatch."""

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
from hft.utils import FEATURE_COLUMNS, TARGET_COLUMNS


def save_gru(
    model,
    path: Path,
    *,
    training_state: training.TrainingState | None = None,
    best_weights: Mapping[str, torch.Tensor] | None = None,
    validation_report: dict | None = None,
    full_validation_report: dict | None = None,
) -> None:
    """Publishes an inference model or a complete validation checkpoint atomically.

    Args:
        model: GRU holding the current weights and resolved configuration.
        path: New or empty artifact directory.
        training_state: Completed-batch cursor; absent for ordinary inference saves.
        best_weights: Best epoch-end weights, separate from the current model.
        validation_report: Optional mini-validation report for these weights.
        full_validation_report: Optional epoch-end validation report.

    Raises:
        FileExistsError: The target contains an existing artifact.
        ValueError: State or best weights are inconsistent.
    """
    if training_state is not None:
        training_state = training.TrainingState.from_dict(training_state.to_dict())
        if (training_state.best_epoch is None) != (best_weights is None):
            raise ValueError("best weights must match best validation state")
        if best_weights is not None:
            _validate_best_weights(model, best_weights)
    path = path.resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        format_version=1,
        kind="gru",
        architecture=model.architecture,
        feature_columns=FEATURE_COLUMNS,
        target_columns=list(TARGET_COLUMNS),
        weights="model.pt",
        seed=model.resolved_config.get("training", {}).get("seed"),
        selected_epoch=None if training_state is not None else model.selected_epoch,
        history=training_state.history
        if training_state is not None
        else [asdict(v) for v in model.history],
    )
    if training_state is not None:
        manifest["training_state"] = "training_state.json"
        manifest["training_status"] = (
            "initial" if training_state.optimizer_steps == 0 else "checkpoint"
        )
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "artifact"
        temporary.mkdir()
        torch.save(
            {k: v.detach().cpu() for k, v in model.network.state_dict().items()},
            temporary / "model.pt",
        )
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
        )
        OmegaConf.save(OmegaConf.create(model.resolved_config), temporary / "resolved_config.yaml")
        if training_state is not None:
            (temporary / "training_state.json").write_text(
                json.dumps(training_state.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
            )
        if best_weights is not None:
            torch.save(
                {k: v.detach().cpu().clone() for k, v in best_weights.items()},
                temporary / "best_model.pt",
            )
        for name, report in (
            ("validation.json", validation_report),
            ("full_validation.json", full_validation_report),
        ):
            if report is not None:
                (temporary / name).write_text(
                    json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
                )
        # A new or empty target is allowed; never remove a nonempty user directory.
        if path.exists():
            path.rmdir()
        temporary.rename(path)


def _validate_best_weights(model, weights: Mapping[str, torch.Tensor]) -> None:
    candidate = deepcopy(model.network).cpu()
    try:
        candidate.load_state_dict(weights)
        if not all(torch.isfinite(value).all() for value in candidate.state_dict().values()):
            raise ValueError("nonfinite best model weights")
    except (RuntimeError, TypeError, KeyError, AttributeError) as error:
        raise ValueError("incompatible best model weights") from error


def load_model(path: Path):
    """Loads legacy inference artifacts and attaches continuation state when present."""
    from .gru import GRUModel
    from .training import EpochRecord

    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("format_version") != 1
        or manifest.get("kind") != "gru"
        or manifest.get("feature_columns") != FEATURE_COLUMNS
        or manifest.get("target_columns") != list(TARGET_COLUMNS)
    ):
        raise ValueError("unsupported or incompatible artifact manifest")
    if manifest.get("weights") != "model.pt":
        raise ValueError("invalid artifact weights filename")
    weights_path = (path / "model.pt").resolve()
    if weights_path.parent != path:
        raise ValueError("weights path escapes artifact directory")
    try:
        model = GRUModel(**manifest["architecture"])
        model.network.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
    except (KeyError, TypeError, RuntimeError) as error:
        raise ValueError("incompatible model architecture or weights") from error
    model.network.eval()
    model.fitted = True
    model.selected_epoch = manifest.get("selected_epoch")
    model.history = [EpochRecord(**v) for v in manifest.get("history", [])]
    model.resolved_config = OmegaConf.to_container(
        OmegaConf.load(path / "resolved_config.yaml"), resolve=True
    )
    model._resume_state = None
    model._resume_best_weights = None
    model._checkpoint_origin = None
    model._resume_architecture = None
    state_path = path / "training_state.json"
    state_name = manifest.get("training_state")
    if state_name is not None and state_name != "training_state.json":
        raise ValueError("invalid training state filename")
    if state_name is not None or state_path.exists():
        if state_path.resolve().parent != path:
            raise ValueError("training state path escapes artifact directory")
        try:
            state = training.TrainingState.from_dict(
                json.loads(state_path.read_text(encoding="utf-8"))
            )
        except OSError as error:
            raise ValueError("missing checkpoint training state") from error
        best = None
        if state.best_epoch is not None:
            best_path = (path / "best_model.pt").resolve()
            if best_path.parent != path:
                raise ValueError("best weights path escapes artifact directory")
            try:
                best = torch.load(best_path, map_location="cpu", weights_only=True)
                _validate_best_weights(model, best)
            except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as error:
                raise ValueError("missing or invalid best weights") from error
        model._resume_state = state
        model._resume_best_weights = best
        model._checkpoint_origin = path
        model._resume_architecture = deepcopy(model.architecture)
    return model

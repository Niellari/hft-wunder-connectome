"""Versioned inference artifacts with explicit supported-model dispatch."""

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from omegaconf import OmegaConf

from hft.utils import FEATURE_COLUMNS, TARGET_COLUMNS


def save_gru(model, path: Path):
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
        selected_epoch=model.selected_epoch,
        history=[asdict(v) for v in model.history],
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
        # A new or empty target is allowed; never remove a nonempty user directory.
        if path.exists():
            path.rmdir()
        temporary.rename(path)


def load_model(path: Path):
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
    return model

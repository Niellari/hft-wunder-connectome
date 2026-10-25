"""Connects Hydra configurations to train/evaluate commands.

These adapters resolve paths, build datasets and models, and publish outputs.
Training mathematics and validation metrics live in their respective modules;
notebooks can call model.fit and evaluate directly without these CLI adapters.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from time import monotonic, sleep

from hydra.utils import get_object, instantiate
from omegaconf import DictConfig, OmegaConf, open_dict

from hft.configuration import resolve_path
from hft.data import SequenceDataset
from hft.evaluation import evaluate
from hft.evaluation.evaluator import evaluate_checkpoints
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
    if getattr(model, "fitted", False):
        model._parent_training_config = deepcopy(model.resolved_config.get("training", {}))
    continuing = cfg.training.get("mode", "auto") == "resume" or (
        cfg.training.get("mode", "auto") == "auto"
        and getattr(model, "_resume_state", None) is not None
    )
    if (
        cfg.training.get("strategy", "single") == "ddp"
        and not continuing
        and (
            cfg.training.get("tuning", {}).get("enabled", False)
            or cfg.training.get("profiling", {}).get("enabled", False)
        )
        and not cfg.get("_training_probe")
    ):
        cfg = _isolated_distributed_settings(cfg)
    model.resolved_config = {**model.resolved_config, **OmegaConf.to_container(cfg, resolve=True)}
    validation_enabled = cfg.data.get("valid") is not None and cfg.data.get(
        "validation_during_fit", True
    )
    checkpoint_path = cfg.outputs.get("checkpoints")
    training = TrainingConfig.from_config(cfg.training)
    if cfg.get("_training_probe"):
        from hft.models.training import measure_distributed_candidate

        if training.mode == "fresh" or (
            training.mode == "auto" and getattr(model, "_resume_state", None) is None
        ):
            model.reset_parameters(training.seed)
        report = measure_distributed_candidate(model, train_data, training)
        report_path = resolve_path(root, cfg._training_probe.report)
        if int(os.environ.get("RANK", "0")) == 0:
            write_report(report_path, report)
        return report_path
    model.fit(
        train_data,
        val_data=_dataset(cfg, "valid") if validation_enabled else None,
        training=training,
        checkpoint_dir=resolve_path(root, checkpoint_path) if checkpoint_path else None,
    )
    if training.strategy != "ddp" or int(os.environ.get("RANK", "0")) == 0:
        model.save(artifact)
    return artifact


def _isolated_distributed_settings(cfg: DictConfig) -> DictConfig:
    """Runs every tuning candidate in disposable torchrun processes before live fit.

    Parent ranks coordinate through an atomic report before creating their own
    process group. An OOM in a child therefore cannot damage the training group.
    """
    project = Path(cfg.project_root).resolve()
    run_id = os.environ.get("TORCHELASTIC_RUN_ID")
    if not run_id:
        raise ValueError("distributed tuning/profiling requires torchrun")
    trial_root = project / "outputs" / ("training-probes-" + re.sub(r"[^a-zA-Z0-9_-]", "_", run_id))
    coordination = trial_root / "selection.json"
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        trial_root.mkdir(parents=True, exist_ok=False)
        result = None
        try:
            options = cfg.training.get("tuning", {})
            tuning = options.get("enabled", False)
            sizes = (
                list(options.get("batch_sizes", [cfg.training.batch_size]))
                if tuning
                else [cfg.training.batch_size]
            )
            lengths = (
                list(dict.fromkeys([cfg.training.chunk_length, *options.get("chunk_lengths", [])]))
                if tuning
                else [cfg.training.chunk_length]
            )
            candidates = []
            for index, (size, length) in enumerate(
                (size, length) for length in lengths for size in sizes
            ):
                probe = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
                with open_dict(probe):
                    probe.project_root = str(project)
                    probe.training.batch_size, probe.training.chunk_length = size, length
                    probe.training.tuning.enabled = False
                    probe.training.log_every_sequences = 0
                    probe._training_probe = {"report": str(trial_root / f"candidate-{index}.json")}
                    if probe.training.get("profiling", {}).get("enabled", False):
                        probe.training.profiling.trace_dir = str(trial_root / f"trace-{index}")
                config_path = trial_root / f"config-{index}.yaml"
                OmegaConf.save(probe, config_path)
                # A nested torchrun must create its own rendezvous and rank variables.
                child_env = {
                    key: value
                    for key, value in os.environ.items()
                    if key
                    not in {
                        "RANK",
                        "LOCAL_RANK",
                        "WORLD_SIZE",
                        "LOCAL_WORLD_SIZE",
                        "MASTER_ADDR",
                        "MASTER_PORT",
                    }
                    and not key.startswith(("TORCHELASTIC_", "ROLE_", "GROUP_"))
                }
                command = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={os.environ.get('WORLD_SIZE', '2')}",
                    "-m",
                    "hft.scripts.train.train",
                    "--config-path",
                    str(trial_root),
                    "--config-name",
                    config_path.stem,
                ]
                process = subprocess.run(
                    command,
                    env=child_env,
                    cwd=project,
                    capture_output=True,
                    text=True,
                    timeout=1800,
                    check=False,
                )
                if process.returncode:
                    message = (process.stdout + process.stderr).lower()
                    status = next(
                        (
                            name
                            for name, marker in (
                                ("oom", "out of memory"),
                                ("nonfinite", "nonfinite"),
                                ("insufficient_data", "insufficient_data"),
                            )
                            if marker in message
                        ),
                        None,
                    )
                    if status is None:
                        raise RuntimeError(f"distributed probe failed: {process.stderr[-3000:]}")
                    report = dict(batch_size=size, chunk_length=length, status=status)
                else:
                    report = json.loads(
                        Path(probe._training_probe.report).read_text(encoding="utf-8")
                    )
                    headroom = report.get("memory_headroom_fraction")
                    if headroom is not None and headroom < 1 - options.get("memory_fraction", 0.85):
                        report["status"] = "memory_headroom"
                candidates.append(report)
            eligible = [
                report
                for report in candidates
                if report["status"] == "ok"
                and (
                    options.get("apply_chunk_length", False)
                    or report["chunk_length"] == cfg.training.chunk_length
                )
            ]
            if not eligible:
                raise ValueError(f"no safe distributed tuning candidate: {candidates}")
            fastest = max(report["rows_per_second"] for report in eligible)
            chosen = min(
                (report for report in eligible if report["rows_per_second"] >= fastest * 0.97),
                key=lambda report: (report["batch_size"], report["chunk_length"]),
            )
            result = {"status": "ok", "selected": chosen, "candidates": candidates}
        except Exception as error:
            result = {"status": "error", "error": str(error)}
        finally:
            write_report(coordination, result)
    else:
        deadline = monotonic() + 7200
        while not coordination.exists():
            if monotonic() > deadline:
                raise TimeoutError("rank 0 distributed probes did not publish their result")
            sleep(0.2)
    result = json.loads(coordination.read_text(encoding="utf-8"))
    if result["status"] != "ok":
        raise RuntimeError(result["error"])
    resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(resolved):
        resolved.training.batch_size = result["selected"]["batch_size"]
        resolved.training.chunk_length = result["selected"]["chunk_length"]
        resolved.training.tuning.enabled = False
        resolved.training.profiling.enabled = False
        resolved.performance_report = result
    return resolved


def evaluate_from_config(cfg: DictConfig, *, validation_only: bool = False) -> dict[str, object]:
    root = Path(cfg.project_root).resolve()
    report_path = resolve_path(root, cfg.outputs.report)
    if report_path.exists():
        raise FileExistsError(f"report already exists: {report_path}")
    split = "valid" if validation_only else cfg.data.split
    if split not in {"train", "valid"}:
        raise ValueError("local evaluation supports labeled train or valid only")
    options = cfg.get("evaluation", {})
    device_options = {
        "device": options.get("device", "cpu"),
        "batch_size": options.get("batch_size", 1),
        "chunk_length": options.get("chunk_length", 512),
    }
    checkpoints = options.get("checkpoints")
    if checkpoints:
        if split != "valid":
            raise ValueError("checkpoint comparison requires the valid split")
        if isinstance(checkpoints, (str, bytes)):
            raise ValueError("evaluation.checkpoints must be a list of artifact paths")
        report = evaluate_checkpoints(
            [resolve_path(root, path) for path in checkpoints],
            _dataset(cfg, split),
            scope=options.get("scope", "limited" if cfg.data.max_sequences else "full"),
            **device_options,
        )
    else:
        artifact = resolve_path(root, cfg.outputs.artifact)
        report = evaluate(
            load_model(artifact),
            _dataset(cfg, split),
            split=split,
            scoring_policy="official" if validation_only else cfg.data.scoring_policy,
            artifact=str(artifact),
            max_sequences=cfg.data.max_sequences,
            **device_options,
        )
    write_report(report_path, report)
    return report

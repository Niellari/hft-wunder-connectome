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
from hft.models import (
    BaseModel,
    BoostingTrainingConfig,
    DeepLOBModel,
    PyTorchModel,
    TrainingConfig,
    XGBoostModel,
    load_model,
)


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
    runtime_override = None
    if target is load_model or is_model_loader:
        if not model_config.get("path"):
            raise ValueError("model.path is required for artifact loading")
        model_config.path = str(resolve_path(root, model_config.path))
        if "feature_compile" in model_config:
            runtime_override = model_config.pop("feature_compile")
            if type(runtime_override) is not str:
                raise ValueError("model.feature_compile must be a string")
    elif isinstance(target, type) and issubclass(target, PyTorchModel):
        width = len(train_data.feature_columns)
        configured = model_config.get("input_size")
        if configured is not None and configured != width:
            raise ValueError("model input_size does not match data feature columns")
        model_config.input_size = width
    model = instantiate(model_config)
    if runtime_override is not None:
        if not isinstance(model, DeepLOBModel):
            raise ValueError("model.feature_compile requires DeepLOB")
        model.feature_compile = runtime_override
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
    training = (
        BoostingTrainingConfig.from_config(cfg.training)
        if isinstance(model, XGBoostModel)
        else TrainingConfig.from_config(cfg.training)
    )
    if cfg.get("_training_probe") and not isinstance(model, XGBoostModel):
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
    if (
        isinstance(model, XGBoostModel)
        or training.strategy != "ddp"
        or int(os.environ.get("RANK", "0")) == 0
    ):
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
            options = TrainingConfig.from_config(cfg.training).tuning
            tuning = options.get("enabled", False)
            sizes = (
                list(options.get("batch_sizes", [cfg.training.batch_size]))
                if tuning
                else [cfg.training.batch_size]
            )
            candidates = []
            for index, size in enumerate(sizes):
                length = cfg.training.chunk_length
                probe = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
                with open_dict(probe):
                    probe.project_root = str(project)
                    probe.training.batch_size, probe.training.chunk_length = size, length
                    probe.training.tuning = {**options, "enabled": False}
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
            eligible = [report for report in candidates if report["status"] == "ok"]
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
        resolved.training.tuning = {
            **TrainingConfig.from_config(cfg.training).tuning,
            "enabled": False,
        }
        resolved.training.profiling = {
            **TrainingConfig.from_config(cfg.training).profiling,
            "enabled": False,
        }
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
        "chunk_length": options.get("chunk_length", 100),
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


def build_registry_dashboard(root: Path, *, template: Path | None = None) -> Path:
    """Builds a deterministic standalone HTML after checking every registered artifact."""
    from hft.models.artifacts import read_registry, registry_lock

    root = Path(root).absolute()
    if template is None:
        local = root / "dashboard_template.html"
        template = (
            local
            if local.is_file()
            else (Path(__file__).parents[3] / "model_registry/dashboard_template.html")
        )
    with registry_lock(root):
        records = read_registry(root)
        source = Path(template).read_text(encoding="utf-8")
        if source.count("__REGISTRY_DATA__") != 1:
            raise ValueError("dashboard template must contain exactly one data placeholder")
        payload = json.dumps(records, ensure_ascii=False, sort_keys=True, allow_nan=False)
        for char, replacement in (
            ("&", "\\u0026"),
            ("<", "\\u003c"),
            (">", "\\u003e"),
            ("\u2028", "\\u2028"),
            ("\u2029", "\\u2029"),
        ):
            payload = payload.replace(char, replacement)
        html = source.replace("__REGISTRY_DATA__", payload)
        with tempfile.NamedTemporaryFile(dir=root, suffix=".html", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_text(html, encoding="utf-8")
            os.replace(temporary, root / "index.html")
        finally:
            temporary.unlink(missing_ok=True)
    return root / "index.html"


def registry_main(argv: list[str] | None = None) -> int:
    """Runs explicit registry operations without changing training CLI behavior."""
    import argparse

    from hft.models.artifacts import (
        attach_submission,
        read_registry,
        record_evaluation,
        record_training_summary,
        register_model,
        registry_lock,
        validate_report_artifact,
    )

    parser = argparse.ArgumentParser(description="Team model registry and offline dashboard")
    commands = parser.add_subparsers(dest="command", required=True)
    registry_parser = commands.add_parser("registry")
    registry_parser.add_argument("--root", type=Path, default=Path("model_registry"))
    actions = registry_parser.add_subparsers(dest="action", required=True)
    for name in ("register", "evaluate", "submission", "training", "validate", "build"):
        sub = actions.add_parser(name)
        if name in {"register", "evaluate"}:
            sub.add_argument(
                "--request", type=Path, help="YAML request; paths use current directory"
            )
            sub.add_argument("--id", dest="instance_id")
            sub.add_argument("--author")
            sub.add_argument("--evaluation-id")
            sub.add_argument("--source", choices=["local", "test_system"])
            for metric in ("score", "t0", "t1", "execution-seconds", "peak-ram"):
                sub.add_argument(f"--{metric}", type=float)
            sub.add_argument("--ram-unit", choices=["MB", "MiB"], default="MB")
            for field in (
                "protocol",
                "dataset",
                "environment",
                "timing-scope",
                "measured-at",
                "note",
                "external-reference",
                "submission-id",
            ):
                sub.add_argument(f"--{field}")
            sub.add_argument(
                "--report", type=Path, help="Import an existing hft evaluator JSON report"
            )
        if name == "register":
            sub.add_argument("--artifact", type=Path, required=True)
            sub.add_argument("--model-ref", help="Existing preset, e.g. models/deeplob/v3")
            sub.add_argument("--label")
            sub.add_argument("--training-commit")
        elif name == "evaluate":
            sub.add_argument("--mode", choices=["add", "supplement", "correct"], default="add")
            sub.add_argument("--reason")
        elif name == "submission":
            sub.add_argument("--id", dest="instance_id", required=True)
            sub.add_argument("--file", type=Path, required=True)
            sub.add_argument("--submission-id", required=True)
            sub.add_argument("--author", required=True)
        elif name == "training":
            sub.add_argument("--id", dest="instance_id", required=True)
            sub.add_argument("--author", required=True)
            for field in ("batches", "epochs", "rows"):
                sub.add_argument(f"--{field}", type=int)
            for field in ("dataset", "note"):
                sub.add_argument(f"--{field}")
    args = parser.parse_args(argv)
    try:
        request, evaluation = {}, {}
        if args.action in {"register", "evaluate"}:
            if args.request:
                request = OmegaConf.to_container(OmegaConf.load(args.request), resolve=True)
                if not isinstance(request, dict):
                    raise ValueError("request must be a YAML mapping")
                evaluation = dict(request.get("evaluation", {}))
                allowed = {"instance_id", "evaluation", "author"}
                if args.action == "register":
                    allowed |= {"model_ref", "label", "training_commit"}
                if set(request) - allowed:
                    raise ValueError(f"unknown request fields: {sorted(set(request) - allowed)}")
            if args.report:
                report = json.loads(args.report.read_text(encoding="utf-8"))
                if report.get("artifact"):
                    if args.action == "register":
                        # Registration has not published its instance yet.
                        from hft.models.artifacts import (
                            _artifact_weights,
                            _registry_core_hash,
                            _registry_hash,
                        )

                        report_artifact = Path(report["artifact"])
                        report_meta = OmegaConf.to_container(
                            OmegaConf.load(report_artifact / "metadata.yaml"), resolve=True
                        )
                        source_meta = OmegaConf.to_container(
                            OmegaConf.load(args.artifact / "metadata.yaml"), resolve=True
                        )
                        if _registry_hash(
                            report_artifact / _artifact_weights(report_meta)
                        ) != _registry_hash(
                            args.artifact / _artifact_weights(source_meta)
                        ) or _registry_core_hash(report_meta) != _registry_core_hash(source_meta):
                            raise ValueError("report artifact does not match registration artifact")
                    else:
                        validate_report_artifact(
                            args.root,
                            args.instance_id or request.get("instance_id"),
                            Path(report["artifact"]),
                        )
                if args.source == "test_system" or evaluation.get("source") == "test_system":
                    raise ValueError("hft report import is for local evaluations")
                evaluation.update(
                    source="local",
                    score=report["weighted_pearson"],
                    t0=report.get("t0"),
                    t1=report.get("t1"),
                    execution_seconds=report["elapsed_seconds"],
                    timing_scope="evaluation_total",
                    measurement_origin="imported_report",
                    source_report=str(args.report),
                )
                if args.timing_scope not in {None, "evaluation_total"}:
                    raise ValueError("report elapsed_seconds measures evaluation_total")
            fields = (
                "evaluation_id",
                "source",
                "score",
                "t0",
                "t1",
                "execution_seconds",
                "protocol",
                "dataset",
                "environment",
                "timing_scope",
                "measured_at",
                "note",
                "external_reference",
                "submission_id",
                "author",
            )
            for field in fields:
                value = getattr(args, field)
                if value is not None:
                    evaluation[field] = value
            if args.report and any(
                getattr(args, key) is not None for key in ("score", "t0", "t1", "execution_seconds")
            ):
                raise ValueError(
                    "do not override measured report values; use a separate evaluation"
                )
            if args.peak_ram is not None:
                evaluation["peak_ram_mb"] = args.peak_ram * (
                    1.048576 if args.ram_unit == "MiB" else 1
                )
                if args.report:
                    evaluation["metric_origins"] = {
                        field: "imported_report"
                        for field in ("score", "t0", "t1", "execution_seconds")
                        if evaluation.get(field) is not None
                    }
                    evaluation["metric_origins"]["peak_ram_mb"] = "user_reported"
                if args.ram_unit == "MiB":
                    note = f"RAM input: {args.peak_ram:g} MiB; normalized to decimal MB"
                    previous_note = evaluation.get("note", "")
                    if args.action == "evaluate" and args.mode != "add" and not previous_note:
                        instance = next(
                            (
                                r
                                for r in read_registry(args.root)
                                if r["registry"]["instance_id"]
                                == (args.instance_id or request.get("instance_id"))
                            ),
                            None,
                        )
                        if instance:
                            check = next(
                                (
                                    e
                                    for e in instance["registry"]["evaluations"]
                                    if e["evaluation_id"] == evaluation.get("evaluation_id")
                                ),
                                None,
                            )
                            if check:
                                previous_note = check["revisions"][-1].get("note", "")
                    evaluation["note"] = (
                        previous_note
                        if note in previous_note
                        else (previous_note + " " + note).strip()
                    )
            instance_id = args.instance_id or request.get("instance_id")
            if args.action == "register":
                evaluation.setdefault(
                    "source", "test_system" if args.artifact.is_file() else "local"
                )
                record = register_model(
                    args.root,
                    args.artifact,
                    instance_id=instance_id,
                    model_ref=args.model_ref or request.get("model_ref"),
                    author=args.author or request.get("author"),
                    evaluation=evaluation,
                    label=args.label or request.get("label"),
                    training_commit=args.training_commit or request.get("training_commit"),
                )
            else:
                if request.get("author") and "author" not in evaluation:
                    evaluation["author"] = request["author"]
                record = record_evaluation(
                    args.root, instance_id, evaluation, mode=args.mode, reason=args.reason
                )
        elif args.action == "submission":
            record = attach_submission(
                args.root,
                args.instance_id,
                args.file,
                submission_id=args.submission_id,
                author=args.author,
            )
        elif args.action == "training":
            summary = {
                key: getattr(args, key)
                for key in ("batches", "epochs", "rows", "dataset", "note")
                if getattr(args, key) is not None
            }
            record = record_training_summary(
                args.root, args.instance_id, summary, author=args.author
            )
        elif args.action == "validate":
            with registry_lock(args.root):
                records = read_registry(args.root)
            print(json.dumps(dict(valid=True, models=len(records))))
            return 0
        else:
            record = None
        try:
            dashboard = build_registry_dashboard(args.root)
        except (OSError, ValueError) as error:
            if args.action != "build":
                raise ValueError(
                    f"record saved; dashboard rebuild failed: {error}. Run registry build"
                ) from error
            raise
        output = dict(dashboard=str(dashboard))
        if record is not None:
            output["instance_id"] = record["registry"]["instance_id"]
            output["evaluations"] = len(record["registry"]["evaluations"])
        print(json.dumps(output, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


def calibration_split(ids, seed):
    """Split whole batches by the published deterministic BLAKE2b protocol."""
    import hashlib

    if type(seed) is not int or seed < 0 or len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("calibration split needs a nonnegative seed and distinct batch IDs")
    if any(type(i) is not int for i in ids):
        raise ValueError("calibration batch IDs must be integers")
    ordered = sorted(
        ids,
        key=lambda i: (
            hashlib.blake2b(f"{seed}:split:{i}".encode(), digest_size=16).digest(),
            i,
        ),
    )
    return ordered[: len(ids) // 2], ordered[len(ids) // 2 :]


def _calibration_digest(value):
    import hashlib

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _calibration_cache(path, identity, phase, seq_ix, compute):
    """Publish complete batch statistics atomically; verify identity on reuse."""
    if path.exists():
        item = json.loads(path.read_text())
        checksum = item.pop("checksum", None)
        if checksum != _calibration_digest(item) or any(
            item.get(k) != v for k, v in dict(identity=identity, phase=phase, seq_ix=seq_ix).items()
        ):
            raise ValueError(f"invalid calibration cache: {path}")
        return item
    from time import perf_counter

    started = perf_counter()
    stats = compute()
    item = dict(
        identity=identity,
        phase=phase,
        seq_ix=seq_ix,
        stats=stats,
        elapsed_seconds=perf_counter() - started,
    )
    item["checksum"] = _calibration_digest(item)
    write_report(path, item)
    return item


def calibrate_from_config(cfg: DictConfig) -> dict:
    """Fit on discovery only, then compare both paths on verification once.

    Small per-batch records are content-addressed by source/data/mask/protocol.
    Verification records additionally bind the exact stored float32 coefficients.
    """
    import platform
    import resource
    from time import perf_counter

    import numpy as np
    import onnxruntime as ort

    from hft.evaluation.evaluator import CalibrationComparison, calibration_predictions
    from hft.models import PretrainedGRUModel
    from hft.models.artifacts import _registry_hash
    from hft.models.training import AffineCalibrationStats

    started = perf_counter()
    root = Path(cfg.project_root).resolve()
    data = _dataset(cfg, "valid")
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    if model_cfg.get("_target_") != "hft.models.gru.PretrainedGRUModel":
        raise ValueError("calibrate requires the frozen GRU v3 preset")
    model_cfg["source"] = str(resolve_path(root, model_cfg["source"]))
    model = instantiate(OmegaConf.create(model_cfg))
    discovery, verification = calibration_split(list(data.sequence_ids), cfg.calibration.seed)
    protocol = dict(
        version="weighted-affine-centered-v1",
        split_algorithm="blake2b(seed:split:seq_ix),digest_size=16;bytes-order,id-tiebreak;floor-half",
        seed=cfg.calibration.seed,
        discovery=discovery,
        verification=verification,
        label_clip=[-2, 2],
        weight="abs(clipped_label)",
        raw_predictions="unclipped",
        variance_threshold=1e-12,
        coefficient_dtype="float32",
        application="float32 multiply then float32 add",
        source_sha256=model.source_sha256,
        data_sha256=_registry_hash(data.path),
        mask_sha256=_registry_hash(data.mask_path) if data.mask_path else None,
        feature_columns=list(data.feature_columns),
        python=platform.python_version(),
        numpy=np.__version__,
        onnxruntime=ort.__version__,
    )
    identity = _calibration_digest(protocol)
    cache = resolve_path(root, cfg.calibration.cache) / identity
    write_manifest = cache / "manifest.json"
    if not write_manifest.exists():
        write_report(write_manifest, dict(identity=identity, protocol=protocol))
    elif json.loads(write_manifest.read_text()) != dict(identity=identity, protocol=protocol):
        raise ValueError("calibration manifest mismatch")
    predictor = model.create_predictor(raw=True)
    stats = AffineCalibrationStats()
    elapsed = dict(discovery=0.0, verification=0.0)
    every = cfg.calibration.get("log_every_batches", 10)
    if type(every) is not int or every < 0:
        raise ValueError("log_every_batches must be nonnegative")

    def discover(batch):
        predictions = calibration_predictions(model, predictor, batch)
        value = AffineCalibrationStats()
        value.add(batch.targets, predictions, batch.need_prediction & batch.is_scored)
        return value.to_dict()

    pending_discovery = [
        seq
        for seq in data.select(discovery).sequence_ids
        if not (cache / "discovery" / f"{seq}.json").exists()
    ]
    discovery_batches = iter(data.select(pending_discovery))
    for count, seq in enumerate(data.select(discovery).sequence_ids, 1):
        item = _calibration_cache(
            cache / "discovery" / f"{seq}.json",
            identity,
            "discovery",
            seq,
            lambda: discover(next(discovery_batches)),
        )
        stats.merge(AffineCalibrationStats.from_dict(item["stats"]))
        elapsed["discovery"] += item["elapsed_seconds"]
        if every and (count % every == 0 or count == len(discovery)):
            print(
                json.dumps(
                    dict(
                        phase="discovery",
                        batches=count,
                        total=len(discovery),
                        elapsed_seconds=elapsed["discovery"],
                    )
                ),
                flush=True,
            )
    model.calibration = stats.fit()
    model.provenance = dict(
        identity=identity, protocol=protocol, discovery_statistics=stats.to_dict()
    )
    model.resolved_config = OmegaConf.to_container(cfg, resolve=True)
    artifact = resolve_path(root, cfg.outputs.artifact)
    if artifact.exists() and any(artifact.iterdir()):
        existing = load_model(artifact)
        if (
            not isinstance(existing, PretrainedGRUModel)
            or existing.source_sha256 != model.source_sha256
            or existing.calibration != model.calibration
            or existing.provenance != model.provenance
        ):
            raise ValueError("existing artifact differs from calibration experiment")
    else:
        model.save(artifact)
    verification_identity = _calibration_digest(
        dict(identity=identity, calibration=model.calibration)
    )
    comparison = CalibrationComparison()

    def verify(batch):
        raw = calibration_predictions(model, predictor, batch)
        value = CalibrationComparison()
        value.add(batch, raw, model.calibration)
        return value.to_dict()

    pending_verification = [
        seq
        for seq in data.select(verification).sequence_ids
        if not (cache / "verification" / verification_identity / f"{seq}.json").exists()
    ]
    verification_batches = iter(data.select(pending_verification))
    for count, seq in enumerate(data.select(verification).sequence_ids, 1):
        item = _calibration_cache(
            cache / "verification" / verification_identity / f"{seq}.json",
            verification_identity,
            "verification",
            seq,
            lambda: verify(next(verification_batches)),
        )
        comparison.merge(CalibrationComparison.from_dict(item["stats"]))
        elapsed["verification"] += item["elapsed_seconds"]
        if every and (count % every == 0 or count == len(verification)):
            print(
                json.dumps(
                    dict(
                        phase="verification",
                        batches=count,
                        total=len(verification),
                        elapsed_seconds=elapsed["verification"],
                    )
                ),
                flush=True,
            )
    report = dict(
        identity=identity,
        verification_identity=verification_identity,
        artifact=str(artifact),
        split="valid-verification",
        protocol=protocol,
        calibration=model.calibration,
        **comparison.result(),
        elapsed_seconds=perf_counter() - started,
        inference_and_statistics_seconds=elapsed,
        peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6,
        verification_note=(
            "This official validation was previously used in the project; "
            "verification does not refit calibration."
        ),
    )
    # Expose the calibrated metric for the existing registry --report importer.
    report.update({k: report["calibrated"][k] for k in ("weighted_pearson", "t0", "t1")})
    report_path = resolve_path(root, cfg.outputs.report)
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        if any(
            existing.get(k) != report[k]
            for k in ("identity", "verification_identity", "raw", "calibrated", "calibration")
        ):
            raise ValueError("existing calibration report differs")
        return existing
    write_report(report_path, report)
    return report


def main(argv=None):
    import argparse
    import sys

    from hft.configuration import compose_notebook_config

    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] != "calibrate":
        return registry_main(argv)
    parser = argparse.ArgumentParser(description="Frozen GRU calibration with Hydra overrides")
    parser.add_argument("--config-dir", type=Path, default=Path(__file__).parents[1] / "configs")
    parser.add_argument("--config-name", default="workflow")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv[1:])
    cfg = compose_notebook_config(
        args.config_dir,
        args.config_name,
        project_root=args.project_root,
        overrides=["models/gru@model=v3", "+calibration=default", *args.overrides],
    )
    print(json.dumps(calibrate_from_config(cfg), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

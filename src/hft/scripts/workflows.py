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
from hft.models import (
    BaseModel,
    BoostingTrainingConfig,
    DeepLOBModel,
    PyTorchModel,
    TrainingConfig,
    XGBoostModel,
    load_model,
)

_DEFAULT_REGISTRY_DASHBOARD = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Connectome · Модели</title><style>
body{max-width:960px;margin:40px auto;padding:0 20px;font:15px/1.5 system-ui;color:#17212b}
table{width:100%;border-collapse:collapse}
th,td{padding:10px;border-bottom:1px solid #d9e0e6;text-align:left}
.empty{padding:32px 0;color:#52606d}code{overflow-wrap:anywhere}
</style></head><body><h1>Модели</h1>
<p>Компактный локальный реестр воспроизводимых артефактов.</p>
<table><thead><tr>
<th>Модель</th><th>Обучающих батчей</th><th>Эпох</th><th>Проверки</th>
</tr></thead>
<tbody id="rows"></tbody></table><p class="empty" id="empty">Модели ещё не зарегистрированы</p>
<script type="application/json" id="registry-data">__REGISTRY_DATA__</script><script>
'use strict';const records=JSON.parse(document.getElementById('registry-data').textContent);
const rows=document.getElementById('rows'),empty=document.getElementById('empty');
for(const record of records){
const registry=record.registry||{},training=registry.training_summary||{};
const values=[registry.instance_id||'',training.batches??'—',training.epochs??'—',
(registry.evaluations||[]).length];const row=document.createElement('tr');
for(const value of values){const cell=document.createElement('td');
cell.textContent=value;row.append(cell)}rows.append(row)}
empty.hidden=records.length>0;
</script></body></html>"""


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
    model.resolved_config = {**model.resolved_config, **OmegaConf.to_container(cfg, resolve=True)}
    validation_enabled = cfg.data.get("valid") is not None and cfg.data.get(
        "validation_during_fit", True
    )
    checkpoint_path = cfg.outputs.get("checkpoints")
    model.fit(
        train_data,
        val_data=_dataset(cfg, "valid") if validation_enabled else None,
        training=(
            BoostingTrainingConfig.from_config(cfg.training)
            if isinstance(model, XGBoostModel)
            else TrainingConfig.from_config(cfg.training)
        ),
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


def build_registry_dashboard(root: Path, *, template: Path | None = None) -> Path:
    """Builds a deterministic standalone HTML after checking every registered artifact."""
    from hft.models.artifacts import read_registry, registry_lock

    root = Path(root).absolute()
    with registry_lock(root):
        records = read_registry(root)
        source = (
            _DEFAULT_REGISTRY_DASHBOARD
            if template is None
            else Path(template).read_text(encoding="utf-8")
        )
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
    registry_parser.add_argument("--root", type=Path, default=Path("models"))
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
                        from hft.models.artifacts import _registry_core_hash, _registry_hash

                        report_artifact = Path(report["artifact"])
                        report_meta = OmegaConf.to_container(
                            OmegaConf.load(report_artifact / "metadata.yaml"), resolve=True
                        )
                        source_meta = OmegaConf.to_container(
                            OmegaConf.load(args.artifact / "metadata.yaml"), resolve=True
                        )
                        if _registry_hash(report_artifact / "weights.pt") != _registry_hash(
                            args.artifact / "weights.pt"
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


if __name__ == "__main__":
    raise SystemExit(registry_main())

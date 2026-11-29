"""Capture before-change artifacts; verify byte-identical export and old resume."""

import argparse
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from hft.data import SequenceDataset
from hft.models import TrainingConfig, load_model
from hft.submission.builder import build_submission
from hft.submission.export import export_deeplob
from hft.utils import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2, allow_nan=False))


def prepare(cfg):
    project = Path(cfg.project_root)
    for source in (
        "src/hft/models/deeplob.py",
        "tests/test_deeplob_features.py",
        "docs/model_workflows.md",
        "CHANGELOG.md",
    ):
        target = ROOT / "before" / source
        if source.startswith("tests/"):
            target = target.with_suffix(target.suffix + ".snapshot")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / source, target)
    shutil.copytree(project / cfg.v4_artifact, ROOT / "old-v4")
    shutil.copytree(project / cfg.old_checkpoint, ROOT / "old-checkpoint")
    with initialize_config_dir(config_dir=str(project / "src/hft/configs"), version_base=None):
        config = compose(
            config_name="workflow", overrides=["~models/gru@model", "+models/deeplob@model=v5"]
        )
    model = instantiate(config.model)
    model.reset_parameters(cfg.seed)
    model.feature_columns = tuple(FEATURE_COLUMNS)
    model.fitted = True
    model.save(ROOT / "old-v5")
    hashes = {}
    for name in ("v4", "v5"):
        model = load_model(ROOT / f"old-{name}")
        target = ROOT / f"before-{name}.onnx"
        export_deeplob(model, target)
        hashes[name] = digest(target)
    write(
        "baseline.json",
        dict(
            onnx_sha256=hashes,
            torch=torch.__version__,
            artifact_sha256={
                name: digest(ROOT / name / "weights.pt")
                for name in ("old-v4", "old-v5", "old-checkpoint")
            },
        ),
    )
    print("BASELINE", hashes, flush=True)


def verify_exports(cfg):
    original = json.loads((ROOT / "baseline.json").read_text())
    results = {}
    for name in ("v4", "v5"):
        model = load_model(ROOT / f"old-{name}")
        target = ROOT / f"after-{name}.onnx"
        export_deeplob(model, target)
        assert target.read_bytes() == (ROOT / f"before-{name}.onnx").read_bytes()
        results[name] = dict(sha256=digest(target), identical=True)
    for name, expected in original["artifact_sha256"].items():
        assert digest(ROOT / name / "weights.pt") == expected
    submission = build_submission(
        ROOT / "old-v4", ROOT / "submission.zip", project_root=Path(cfg.project_root)
    )
    write("export-verification.json", dict(exports=results, submission=submission))
    print("EXPORT VERIFIED", results, flush=True)


def steps(model):
    return sorted(
        {float(value["step"]) for value in model._resume_payload["optimizer"]["state"].values()}
    )


def resume(cfg):
    model = load_model(ROOT / "old-checkpoint")
    state = model._resume_state
    before = steps(model)
    recipe = replace(TrainingConfig(**state.training_config), epochs=2, device=cfg.cuda_device)
    train = SequenceDataset(state.train_source["path"], seq_ids=state.train_source["sequence_ids"])
    valid = SequenceDataset(
        state.validation_source["path"], seq_ids=state.validation_source["sequence_ids"]
    )
    model.fit(train, val_data=valid, training=recipe, checkpoint_dir=ROOT / "continued")
    checkpoint = (
        ROOT / "continued" / f"batch-{state.train_batches_seen + len(train.sequence_ids):010d}"
    )
    loaded = load_model(checkpoint)
    after = steps(loaded)
    assert before == [79.0] and after == [158.0]
    assert loaded._resume_state.next_epoch == 3
    model.save(ROOT / "continued-artifact")
    write(
        "resume-verification.json",
        dict(
            passed=True,
            before_adamw_steps=before,
            after_adamw_steps=after,
            next_epoch=3,
            history=[record.epoch for record in model.history],
            checkpoint=str(checkpoint),
            validation=model.history[-1].validation,
        ),
    )
    print("RESUME VERIFIED", before, after, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "exports", "resume"])
    args = parser.parse_args()
    cfg = OmegaConf.load(ROOT / "config.yaml")
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    if args.phase == "prepare":
        prepare(cfg)
    elif args.phase == "exports":
        verify_exports(cfg)
    else:
        resume(cfg)

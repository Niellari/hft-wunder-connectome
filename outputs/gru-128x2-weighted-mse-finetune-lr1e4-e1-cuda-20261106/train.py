"""Run the existing GRU recipe from fresh initialization; keep outputs isolated."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "source_snapshot"))

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.configuration import compose_notebook_config, resolve_path
from hft.data import SequenceDataset
from hft.evaluation import evaluate
from hft.models import load_model
from hft.models.training import TrainingConfig
from hft.scripts.workflows import write_report

launch = OmegaConf.load(sys.argv[1])
root = Path(launch.project_root).resolve()
out = resolve_path(root, launch.output_dir)
started = perf_counter()
status = dict(
    pid=os.getpid(),
    state="running",
    phase="initializing",
    started_msk=datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
)


def update(**values):
    status.update(values)
    status["updated_msk"] = datetime.now(ZoneInfo("Europe/Moscow")).isoformat()
    tmp = out / "status.tmp"
    tmp.write_text(json.dumps(status, indent=2, allow_nan=False))
    os.replace(tmp, out / "status.json")


try:
    torch.set_num_threads(launch.runtime.torch_threads)
    torch.set_num_interop_threads(launch.runtime.torch_interop_threads)
    torch.backends.cuda.matmul.allow_tf32 = launch.runtime.allow_tf32
    torch.backends.cudnn.allow_tf32 = launch.runtime.allow_tf32
    pa.set_cpu_count(launch.runtime.arrow_cpu_threads)
    pa.set_io_thread_count(launch.runtime.arrow_io_threads)
    cfg = compose_notebook_config(
        out / "source_snapshot/hft/configs",
        "workflow",
        project_root=root,
        overrides=list(launch.overrides),
    )
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    assert cfg.training.learning_rate == 0.0001
    assert (
        cfg.model.hidden_size == 128 and cfg.model.num_layers == 2 and cfg.training.device == "cuda"
    )
    assert torch.cuda.is_available()
    update(
        phase="training",
        train_batches=10607,
        valid_batches=1873,
        epochs=1,
        loss="weighted_mse",
        initialization="best_checkpoint_weights",
        device=torch.cuda.get_device_name(0),
    )
    initial_artifact = resolve_path(root, launch.initial_artifact)
    model = load_model(initial_artifact)
    assert model._resume_state is None
    before = {
        key: value.detach().cpu().clone() for key, value in model.network.state_dict().items()
    }
    initialization_checks = []

    def retain_pretrained_parameters(seed):
        # Local experiment hook: the common fit loop still owns all training.
        torch.manual_seed(seed)
        assert all(
            torch.equal(value, model.network.state_dict()[key].detach().cpu())
            for key, value in before.items()
        )
        initialization_checks.append(True)

    model.reset_parameters = retain_pretrained_parameters
    model.resolved_config = OmegaConf.to_container(cfg, resolve=True)
    model.resolved_config["fine_tuning"] = dict(
        initial_artifact=str(initial_artifact), optimizer_policy=str(launch.optimizer_policy)
    )
    train_data = SequenceDataset(resolve_path(root, cfg.data.train))
    valid_data = SequenceDataset(
        resolve_path(root, cfg.data.valid), mask_path=resolve_path(root, cfg.data.valid_mask)
    )
    assert len(train_data.sequence_ids) == 10607 and len(valid_data.sequence_ids) == 1873
    model.fit(
        train_data,
        val_data=valid_data,
        training=TrainingConfig.from_config(cfg.training),
        checkpoint_dir=resolve_path(root, cfg.outputs.checkpoints),
    )
    assert initialization_checks == [True], "Pretrained initialization was not preserved"
    artifact = resolve_path(root, cfg.outputs.artifact)
    del model.reset_parameters
    model.save(artifact)
    model = load_model(artifact)
    assert sum(p.numel() for p in model.network.parameters()) == 192258
    full = dict(
        model.history[-1]["validation"]
        if isinstance(model.history[-1], dict)
        else model.history[-1].validation
    )
    write_report(resolve_path(root, cfg.outputs.report), full)
    update(phase="verification", artifact=str(artifact))
    reference = json.loads(resolve_path(root, launch.reference_report).read_text())
    model.network.to("cuda")
    data = SequenceDataset(
        resolve_path(root, cfg.data.valid), mask_path=resolve_path(root, cfg.data.valid_mask)
    ).select(reference["protocol"]["verification"])
    report = evaluate(model, data, split="valid", artifact=str(artifact))
    report.update(
        experiment="GRU128x2 / weighted MSE / fine-tuning / lr 0.0001 / one epoch",
        reference_raw_wp=reference["raw"]["weighted_pearson"],
        reference_calibrated_wp=reference["calibrated"]["weighted_pearson"],
        verification_seq_ids=list(data.sequence_ids),
        parameters=sum(p.numel() for p in model.network.parameters()),
        training_loss="weighted_mse",
        initialization="best_checkpoint_weights",
        epochs=1,
    )
    write_report(out / "verification.json", report)
    update(
        state="completed",
        phase="completed",
        validation_wp=full["weighted_pearson"],
        verification_wp=report["weighted_pearson"],
        elapsed_seconds=perf_counter() - started,
    )
    print(json.dumps(status), flush=True)
except BaseException as error:
    update(
        state="failed",
        error=f"{type(error).__name__}: {error}",
        elapsed_seconds=perf_counter() - started,
    )
    raise

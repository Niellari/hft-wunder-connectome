"""Continue full DeepLOB v5 weighted-MSE training from epoch one and export the best weights."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "source_snapshot"))

from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
import traceback
from zoneinfo import ZoneInfo

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from hft.models import load_model
from hft.scripts.workflows import train_from_config
from hft.submission.builder import build_submission


RUN = Path(__file__).resolve().parent
STARTED = datetime.now(ZoneInfo("Europe/Moscow")).isoformat()


def write_json(name, value):
    with tempfile.NamedTemporaryFile(dir=RUN, mode="w", delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        temporary = Path(stream.name)
    os.replace(temporary, RUN / name)


def status(state, phase, **details):
    write_json("status.json", dict(state=state, phase=phase, pid=os.getpid(),
               started_msk=STARTED,
               updated_msk=datetime.now(ZoneInfo("Europe/Moscow")).isoformat(), **details))


def main():
    status("running", "preparing")
    launch = OmegaConf.load(RUN / "launch-config.yaml")
    root = Path(launch.project_root)
    assert RUN == root / launch.output_dir
    torch.set_num_threads(launch.runtime.torch_threads)
    torch.set_num_interop_threads(launch.runtime.torch_interop_threads)
    pa.set_cpu_count(launch.runtime.arrow_cpu_threads)
    pa.set_io_thread_count(launch.runtime.arrow_io_threads)
    torch.backends.cuda.matmul.allow_tf32 = launch.runtime.allow_tf32
    torch.backends.cudnn.allow_tf32 = launch.runtime.allow_tf32
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; full training will not fall back to CPU")
    overrides = ["training=gpu", "~models/gru@model", f"+models/deeplob@model={launch.preset}",
                 f"project_root={root}", f"outputs.artifact={RUN / 'artifact'}",
                 f"outputs.checkpoints={RUN / 'checkpoints'}",
                 f"outputs.report={RUN / 'validation.json'}",
                 f"outputs.submission={RUN / 'submission.zip'}"]
    overrides.extend(f"training.{key}={value}" for key, value in launch.training_overrides.items())
    with initialize_config_dir(config_dir=str(RUN / "source_snapshot/hft/configs"), version_base="1.3"):
        cfg = compose(config_name="workflow", overrides=overrides)
    cfg.model = OmegaConf.create(dict(_target_="hft.models.load_model", path=launch.resume_from))
    OmegaConf.save(cfg, RUN / "config.yaml", resolve=True)
    assert cfg.training.loss.name == "weighted_mse"
    assert cfg.training.epochs == 6
    counts = {}
    for split, expected in (("train", 10607), ("valid", 1873)):
        path = root / cfg.data[split]
        metadata = pq.ParquetFile(path).metadata
        assert metadata.num_row_groups == expected
        assert metadata.num_rows == expected * 20000
        counts[split] = dict(path=str(path), batches=expected, events=metadata.num_rows,
                             file_bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    assert cfg.data.max_sequences is None
    files = ["src/hft/models/deeplob.py", "src/hft/models/base.py", "src/hft/models/training.py",
             "src/hft/models/artifacts.py", "src/hft/scripts/workflows.py"]
    patch = subprocess.check_output(["git", "diff", "HEAD", "--", "src/hft"], cwd=root)
    (RUN / "source.patch").write_bytes(patch)
    write_json("manifest.json", dict(
        data=counts, resume_from=launch.resume_from, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(),
        configuration=OmegaConf.to_container(cfg, resolve=True),
        runtime=OmegaConf.to_container(launch.runtime),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
        git_branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=root).decode().strip(),
        source_sha256={name: hashlib.sha256((RUN / "source_snapshot" / name.removeprefix("src/")).read_bytes()).hexdigest() for name in files},
        experimental_loss="weighted_mse", reported_training_statistic="ordinary_mse",
    ))
    print("START", json.dumps(dict(data=counts, gpu=torch.cuda.get_device_name(0),
                                  training=OmegaConf.to_container(cfg.training))), flush=True)
    status("running", "training", train_batches=10607, valid_batches=1873)
    started = perf_counter()
    artifact = train_from_config(cfg)
    workflow_seconds = perf_counter() - started
    status("running", "exporting", fit_workflow_seconds=workflow_seconds)
    trained = load_model(artifact)
    assert [item.epoch for item in trained.history] == [1, 2, 3, 4, 5, 6]
    latest_validation = trained.history[-1].validation
    validation = next(item.validation for item in trained.history if item.epoch == trained.selected_epoch)
    assert latest_validation["blocks"] == 1873 and latest_validation["rows_seen"] == 37460000
    for item in trained.history:
        write_json(f"epoch{item.epoch}-validation.json", item.validation)
    write_json("epoch-scores.json", [dict(epoch=item.epoch, weighted_pearson=item.validation["weighted_pearson"], t0=item.validation["t0"], t1=item.validation["t1"]) for item in trained.history])
    write_json("validation.json", validation)
    checkpoint = RUN / "checkpoints/batch-0000063642"
    state = OmegaConf.load(checkpoint / "metadata.yaml").training_state
    assert state.continuation_mode == "restore_optimizer" and state.next_epoch == 7
    submission = build_submission(artifact, RUN / "submission.zip", project_root=root)
    result = dict(fit_workflow_seconds=workflow_seconds, selected_epoch=trained.selected_epoch,
                  history=[asdict(item) for item in trained.history], validation=validation,
                  latest_validation=latest_validation, resume_from=launch.resume_from,
                  artifact=str(artifact), continuation_checkpoint=str(checkpoint),
                  submission=submission, peak_torch_cuda_mib=torch.cuda.max_memory_allocated()/1024**2)
    write_json("results.json", result)
    print("RESULT", json.dumps(dict(selected_epoch=trained.selected_epoch, weighted_pearson=validation["weighted_pearson"], epoch_scores=[dict(epoch=item.epoch, weighted_pearson=item.validation["weighted_pearson"]) for item in trained.history], submission=str(RUN / "submission.zip"))), flush=True)
    status("completed", "done", artifact=str(artifact), continuation_checkpoint=str(checkpoint),
           weighted_pearson=validation["weighted_pearson"],
           last_epoch_weighted_pearson=latest_validation["weighted_pearson"],
           selected_epoch=trained.selected_epoch, fit_workflow_seconds=workflow_seconds,
           submission=str(RUN / "submission.zip"))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        status("failed", "error", error=repr(error))
        traceback.print_exc()
        raise

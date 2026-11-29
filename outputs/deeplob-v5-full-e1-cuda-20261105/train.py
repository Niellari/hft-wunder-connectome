"""Train DeepLOB v5 for one full CUDA epoch and export its submission."""

from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import logging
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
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
    overrides.extend(f"model.{key}={value}" for key, value in launch.model_overrides.items())
    with initialize_config_dir(config_dir=str(root / "src/hft/configs"), version_base="1.3"):
        cfg = compose(config_name="workflow", overrides=overrides)
    OmegaConf.save(cfg, RUN / "config.yaml", resolve=True)
    assert len(cfg.model.extra_feature_names) == 94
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
             "src/hft/models/artifacts.py", "src/hft/scripts/workflows.py",
             "src/hft/configs/models/deeplob/base.yaml", "src/hft/configs/models/deeplob/v5.yaml"]
    patch = subprocess.check_output(["git", "diff", "HEAD", "--", "src/hft"], cwd=root)
    (RUN / "source.patch").write_bytes(patch)
    write_json("manifest.json", dict(
        data=counts, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(),
        configuration=OmegaConf.to_container(cfg, resolve=True),
        runtime=OmegaConf.to_container(launch.runtime),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
        git_branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=root).decode().strip(),
        source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files},
    ))
    print("START", json.dumps(dict(data=counts, gpu=torch.cuda.get_device_name(0),
                                  training=OmegaConf.to_container(cfg.training))), flush=True)
    status("running", "training", train_batches=10607, valid_batches=1873)
    from hft.evaluation import evaluator
    original_validation = evaluator.evaluate_validation

    def tracked_validation(*args, **kwargs):
        status("running", "validation", epoch=kwargs.get("epoch"),
               train_batches_seen=kwargs.get("train_batches_seen"), valid_batches=1873,
               device=str(cfg.training.device))
        print("VALIDATION_START", json.dumps(dict(epoch=kwargs.get("epoch"),
              valid_batches=1873, device=str(cfg.training.device))), flush=True)
        return original_validation(*args, **kwargs)

    evaluator.evaluate_validation = tracked_validation
    started = perf_counter()
    artifact = train_from_config(cfg)
    workflow_seconds = perf_counter() - started
    status("running", "exporting", fit_workflow_seconds=workflow_seconds)
    trained = load_model(artifact)
    assert len(trained.history) == 1
    validation = trained.history[0].validation
    assert validation["blocks"] == 1873 and validation["rows_seen"] == 37460000
    write_json("validation.json", validation)
    checkpoint = RUN / "checkpoints/batch-0000010607"
    state = OmegaConf.load(checkpoint / "metadata.yaml").training_state
    assert state.continuation_mode == "restore_optimizer" and state.next_epoch == 2
    submission = build_submission(artifact, RUN / "submission.zip", project_root=root)
    result = dict(fit_workflow_seconds=workflow_seconds, selected_epoch=trained.selected_epoch,
                  history=[asdict(item) for item in trained.history], validation=validation,
                  artifact=str(artifact), continuation_checkpoint=str(checkpoint),
                  submission=submission, peak_torch_cuda_mib=torch.cuda.max_memory_allocated()/1024**2)
    write_json("results.json", result)
    print("RESULT", json.dumps(result), flush=True)
    status("completed", "done", artifact=str(artifact), continuation_checkpoint=str(checkpoint),
           weighted_pearson=validation["weighted_pearson"], fit_workflow_seconds=workflow_seconds,
           submission=str(RUN / "submission.zip"))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        status("failed", "error", error=repr(error))
        traceback.print_exc()
        raise

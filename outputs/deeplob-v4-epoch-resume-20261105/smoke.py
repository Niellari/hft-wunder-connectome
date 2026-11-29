"""Real full-batch CUDA epoch continuation and CPU deployment smoke."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import zipfile

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from hft.data import SequenceDataset
from hft.models import TrainingConfig, load_model
from hft.submission.builder import build_submission

OUTPUT = Path(__file__).resolve().parent
cfg = OmegaConf.load(OUTPUT / "config.yaml")
root = Path(cfg.project_root)
assert torch.cuda.is_available()
torch.set_num_threads(cfg.threads)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.reset_peak_memory_stats()
train = SequenceDataset(root / "data/train.parquet").select([cfg.train_id])
valid = SequenceDataset(root / "data/valid.parquet").select([cfg.valid_id])
training = TrainingConfig.from_config(cfg.training)
with initialize_config_dir(config_dir=str(root / "src/hft/configs"), version_base=None):
    composed = compose(config_name="workflow", overrides=["~models/gru@model", f"+models/deeplob@model={cfg.preset}"])
model = instantiate(composed.model)
started = perf_counter()
model.fit(train, val_data=valid, training=training, checkpoint_dir=OUTPUT / "epoch-1")
first_seconds = perf_counter() - started
checkpoint = OUTPUT / "epoch-1/batch-0000000001"
resumed = load_model(checkpoint)
assert resumed._resume_state.next_epoch == 2
assert resumed._resume_payload is not None
initial_steps = [float(state["step"]) for state in resumed._resume_payload["optimizer"]["state"].values()]
assert min(initial_steps) > 0
started = perf_counter()
resumed.fit(train, val_data=valid, training=replace(training, epochs=2), checkpoint_dir=OUTPUT / "epoch-2")
second_seconds = perf_counter() - started
resumed.save(OUTPUT / "artifact")
final = load_model(OUTPUT / "epoch-2/batch-0000000002")
final_steps = [float(state["step"]) for state in final._resume_payload["optimizer"]["state"].values()]
assert all(after > before for before, after in zip(initial_steps, final_steps, strict=True))
assert all(torch.isfinite(p).all() for p in resumed.network.parameters())
assert len(resumed.history) == 2
checkpoint_export = build_submission(checkpoint, OUTPUT / "epoch-1.zip", project_root=root)
inference_export = build_submission(OUTPUT / "artifact", OUTPUT / "submission.zip", project_root=root)
for name in ("epoch-1.zip", "submission.zip"):
    with zipfile.ZipFile(OUTPUT / name) as archive:
        assert set(archive.namelist()) == {"solution.py", "model.onnx", "deployment.json"}
result = dict(
    torch=torch.__version__, gpu=torch.cuda.get_device_name(),
    train_ids=train.sequence_ids, valid_ids=valid.sequence_ids,
    train_events_per_epoch=20000, validation_events=20000,
    first_epoch_seconds=first_seconds, resumed_epoch_seconds=second_seconds,
    optimizer_step_after_epoch_1=initial_steps, optimizer_step_after_epoch_2=final_steps,
    selected_epoch=resumed.selected_epoch,
    validation_wp=[r.validation["weighted_pearson"] for r in resumed.history],
    checkpoint_bytes=(checkpoint / "weights.pt").stat().st_size,
    inference_bytes=(OUTPUT / "artifact/weights.pt").stat().st_size,
    peak_torch_cuda_mib=torch.cuda.max_memory_allocated() / 1024**2,
    checkpoint_export=checkpoint_export, inference_export=inference_export,
    limitations="One real training batch and one validation batch; verifies continuation/deployment, not generalization or total competition runtime.",
)
(OUTPUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
print(json.dumps(result, indent=2), flush=True)

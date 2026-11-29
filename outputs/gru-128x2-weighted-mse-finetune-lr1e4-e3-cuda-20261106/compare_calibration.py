"""Measure raw and post-hoc calibrated fresh GRU on the original batch split."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "source_snapshot"))

import argparse
import json
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.configuration import resolve_path
from hft.data import SequenceDataset
from hft.evaluation.evaluator import CalibrationComparison
from hft.models import load_model
from hft.models.artifacts import _registry_hash
from hft.models.training import AffineCalibrationStats
from hft.scripts.workflows import write_report

out = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--artifact", type=Path, default=out / "artifact")
parser.add_argument("--output", type=Path, default=out / "calibration-comparison.json")
args = parser.parse_args()
launch = OmegaConf.load(out / "launch-config.yaml")
root = Path(launch.project_root)
cfg = OmegaConf.load(out / "config.yaml")
# Analysis can run while the orchestration status is still in its analysis phase.
training_report = json.loads((out / "validation.json").read_text())
assert training_report["scope"] == "full"
assert training_report["train_batches_seen"] == 10607 * cfg.training.epochs
assert (out / "artifact/weights.pt").is_file()
torch.set_num_threads(launch.runtime.torch_threads)
torch.set_num_interop_threads(launch.runtime.torch_interop_threads)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
pa.set_cpu_count(launch.runtime.arrow_cpu_threads)
pa.set_io_thread_count(launch.runtime.arrow_io_threads)
ref = json.loads(resolve_path(root, launch.reference_report).read_text())
model = load_model(args.artifact)
model.network.to("cuda")
data = SequenceDataset(
    resolve_path(root, cfg.data.valid), mask_path=resolve_path(root, cfg.data.valid_mask)
)
started = perf_counter()
stats = AffineCalibrationStats()
for count, output in enumerate(model.predict(data.select(ref["protocol"]["discovery"])), 1):
    batch = output.sequence
    stats.add(batch.targets, output.predictions, batch.need_prediction & batch.is_scored)
    if count % 100 == 0:
        print(json.dumps(dict(phase="calibration-discovery", batches=count)), flush=True)
coefficients = stats.fit()
comparison = CalibrationComparison()
for count, output in enumerate(model.predict(data.select(ref["protocol"]["verification"])), 1):
    comparison.add(output.sequence, output.predictions, coefficients)
    if count % 100 == 0:
        print(json.dumps(dict(phase="calibration-verification", batches=count)), flush=True)
report = dict(
    artifact=str(args.artifact.resolve()),
    weights_sha256=_registry_hash(args.artifact / "weights.pt"),
    **comparison.result(),
    calibration=coefficients,
    discovery_batches=len(ref["protocol"]["discovery"]),
    verification_batches=len(ref["protocol"]["verification"]),
    reference_report=str(resolve_path(root, launch.reference_report)),
    reference_raw_wp=ref["raw"]["weighted_pearson"],
    reference_calibrated_wp=ref["calibrated"]["weighted_pearson"],
    elapsed_seconds=perf_counter() - started,
    calibration_storage=(
        "Analysis only: native artifact remains raw; coefficients are stored in this report."
    ),
)
write_report(args.output, report)
print(json.dumps(report), flush=True)

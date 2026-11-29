"""Agreed expanded real run, common workflow, with observational progress and resources."""
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
from omegaconf import OmegaConf
sys.path.insert(0, str(Path(__file__).resolve().parent / 'source_snapshot'))
from hft.models import load_model
from hft.models.boosting import XGBoostModel
import hft.models.boosting as boosting_module
from hft.scripts.workflows import train_from_config, write_report
from hft.submission.builder import build_submission

ROOT = Path.cwd()
RUN = Path(__file__).resolve().parent
START = time.perf_counter()
phase = 'setup'
stop = threading.Event()
peaks = dict(process_rss_mib=0., process_gpu_mib=0.)

def log(message):
    print(f'[{time.perf_counter()-START:.1f}s] {message}', flush=True)

def resources():
    proc = psutil.Process()
    while not stop.is_set():
        peaks['process_rss_mib'] = max(peaks['process_rss_mib'], proc.memory_info().rss/2**20)
        try:
            rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True, timeout=5).splitlines()
            for row in rows:
                pid, mib = row.split(',')
                if int(pid) == os.getpid():
                    peaks['process_gpu_mib'] = max(peaks['process_gpu_mib'], float(mib))
        except (subprocess.SubprocessError, ValueError):
            pass
        temporary = RUN / 'progress.json.tmp'
        temporary.write_text(json.dumps(dict(pid=os.getpid(), phase=phase, elapsed_seconds=time.perf_counter()-START, **peaks), indent=2)+'\n')
        temporary.replace(RUN/'progress.json')
        stop.wait(2)

class ProgressSource:
    def __init__(self, source):
        self.source = source
        self.sequence_ids = source.sequence_ids
    def __iter__(self):
        for i, batch in enumerate(self.source, 1):
            yield batch
            del batch
            if i == 1 or i % 32 == 0 or i == len(self.sequence_ids):
                log(f'feature matrix: {i}/{len(self.sequence_ids)} full batches')

original_calibration = boosting_module.fit_boosting_features

def calibrate(recipe, source, steps, limits):
    global phase
    phase = 'calibration'
    log(f'Calibrating {recipe} on selected train data only')
    result = original_calibration(recipe, source, steps, limits)
    log('Feature calibration complete')
    return result

boosting_module.fit_boosting_features = calibrate
original_matrix = XGBoostModel._matrix
original_predict = XGBoostModel.predict

def matrix(self, source, count, *, scored=False):
    global phase
    phase = 'feature_matrix'
    result = original_matrix(self, ProgressSource(source), count, scored=scored)
    phase = 'native_fit'
    return result

def predict(self, data):
    global phase
    phase = 'full_validation'
    total = len(data.sequence_ids) if hasattr(data, 'sequence_ids') else None
    for i, output in enumerate(original_predict(self, data), 1):
        yield output
        if i == 1 or i % 32 == 0 or i == total:
            log(f'validation: {i}/{total} full batches')

cfg = OmegaConf.load(RUN/'config.yaml')
OmegaConf.save(cfg, RUN/'config.yaml', resolve=True)
manifest = dict(python=sys.version, executable=sys.executable,
    dependencies={name:importlib.metadata.version(name) for name in ('xgboost','numpy','pyarrow','onnx','onnxruntime','torch')},
    git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/hft').rglob('*.py')},
    device=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
    limits=dict(train_batches=cfg.training.max_train_batches,rows_per_batch=cfg.training.rows_per_batch,rounds=cfg.training.rounds,seed=cfg.training.seed,validation='all1873batches'),
    progress_wrappers='observation only: _matrix input re-iterable view and predict yielding original outputs; no math/config changes')
write_report(RUN/'provenance.json', manifest)
thread = threading.Thread(target=resources,daemon=True)
thread.start()
XGBoostModel._matrix = matrix
XGBoostModel.predict = predict
try:
    log(f'Starting common train workflow: {cfg.training.max_train_batches} x{cfg.training.rows_per_batch}, {cfg.training.device}, {cfg.training.rounds} rounds, full official validation')
    artifact = train_from_config(cfg)
    fit_validation_seconds = time.perf_counter()-START
    XGBoostModel._matrix = original_matrix
    XGBoostModel.predict = original_predict
    phase = 'export'
    model = load_model(artifact)
    write_report(RUN/'validation.json', model.validation_report)
    write_report(RUN/'curve.json', dict(history=model.history))
    log('Saved native weights and full validation; building isolated CPU ZIP')
    deployment = build_submission(artifact, RUN/'submission.zip', project_root=ROOT)
    write_report(RUN/'build-report.json', deployment)
    phase = 'complete'
    write_report(RUN/'result.json', dict(passed=True, fit_validation_seconds=fit_validation_seconds,
        elapsed_seconds=time.perf_counter()-START, validation=model.validation_report,
        actual_device=model.training_state['actual_device'], trained_rounds=model.trained_rounds,
        train_rows=model.training_state['train_rows'], train_batches=model.training_state['train_batches'],
        peak_resources=peaks, deployment=deployment,
        weights_sha256=hashlib.sha256((artifact/'weights.json').read_bytes()).hexdigest()))
    log('Run completed')
except BaseException as error:
    phase = 'failed'
    (RUN/'failure.json').write_text(json.dumps(dict(error=repr(error), elapsed_seconds=time.perf_counter()-START, peak_resources=peaks),indent=2)+'\n')
    raise
finally:
    XGBoostModel._matrix = original_matrix
    XGBoostModel.predict = original_predict
    boosting_module.fit_boosting_features = original_calibration
    stop.set()
    thread.join(timeout=7)
    (RUN/'resource-peaks.json').write_text(json.dumps(peaks,indent=2)+'\n')
    (RUN/'progress.json').write_text(json.dumps(dict(pid=os.getpid(),phase=phase,elapsed_seconds=time.perf_counter()-START,**peaks),indent=2)+'\n')

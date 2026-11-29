"""Build smoke-trained real-data artifacts and verify full causal derivatives."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import zipfile

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
import torch

from hft.data import SequenceDataset
from hft.models import TrainingConfig
from hft.submission.builder import build_submission
from hft.utils import DataPoint

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
CONFIG = json.loads((ROOT / 'config.json').read_text())


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    source = (ROOT / CONFIG['source']).resolve()
    features_path = ROOT / 'features.npy'
    if not features_path.exists():
        os.link(source / 'features.npy', features_path)
    features = np.load(features_path)
    train = next(iter(SequenceDataset(PROJECT / 'data/train.parquet', max_sequences=1)))
    spec = importlib.util.spec_from_file_location('feature_oracle', PROJECT / 'tests/test_deeplob_features.py')
    test_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_module)
    provenance = {}
    for name, version in [('baseline', 'v3'), ('v4', 'v4'), ('v5', 'v5')]:
        with initialize_config_dir(config_dir=str(PROJECT / 'src/hft/configs'), version_base=None):
            cfg = compose(config_name='workflow', overrides=['~models/gru@model', f'+models/deeplob@model={version}'])
        model = instantiate(cfg.model)
        model.fit([train], training=TrainingConfig(chunk_length=1000, log_every_sequences=0, seed=42))
        artifact = ROOT / 'artifacts' / version
        model.save(artifact)
        report = build_submission(artifact, ROOT / f'{version}.zip', project_root=PROJECT)
        with zipfile.ZipFile(ROOT / f'{version}.zip') as archive:
            archive.extractall(ROOT / name)
        runtime_spec = importlib.util.spec_from_file_location('runtime_' + name, ROOT / name / 'solution.py')
        module = importlib.util.module_from_spec(runtime_spec)
        runtime_spec.loader.exec_module(module)
        callback = module.PredictionModel()
        for batch, rows in enumerate(features[:, :256]):
            predictor = model.create_predictor()
            for step, row in enumerate(rows):
                expected_value = predictor.predict_step(row)
                actual_value = callback.predict(DataPoint(100 + batch, step, step >= 99, row))
                if step >= 99:
                    np.testing.assert_allclose(actual_value, expected_value, rtol=1e-4, atol=1e-5)
                for current, reference in zip(callback.states, predictor.state, strict=True):
                    np.testing.assert_allclose(current, reference.numpy(), rtol=1e-4, atol=1e-5)
        branch = model.network.extra_branch
        if branch is not None:
            expected = test_module.oracle(features, branch.names)
            # Five batch elements are independent; all 100000 events compared.
            with torch.inference_mode():
                actual, _ = branch.features(torch.from_numpy(features), branch.initial_state(5))
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)
            error = float(np.max(np.abs(actual.numpy() - expected)))
        else:
            error = 0.
        provenance[name] = dict(version=version, parameters=sum(p.numel() for p in model.network.parameters()),
            train_batch_id=train.seq_ix, training='one real full train batch, seed42, MSE; no validation or quality claim',
            features=list(branch.names) if branch is not None else [], full_real_feature_oracle_max_error=error,
            model_sha256=hashlib.sha256((ROOT/name/'model.onnx').read_bytes()).hexdigest(),
            weights_sha256=hashlib.sha256((artifact/'weights.pt').read_bytes()).hexdigest(), report=report)
        print(name, json.dumps(provenance[name]), flush=True)
    manifest = json.loads((source/'manifest.json').read_text())
    manifest.update(purpose='v3 versus v4/v5 causal history branch; no quality evaluation', variants=['baseline','v4','v5'],
        models=provenance, feature_file_sha256=hashlib.sha256(features_path.read_bytes()).hexdigest())
    for key in ('source_weights','weights_sha256','weights_provenance','original_runtime_sha256','unchanged_transitions','dispatch_byte_exact_i1_hits'):
        manifest.pop(key, None)
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()

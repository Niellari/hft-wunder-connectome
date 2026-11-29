"""Exact real-data CUDA GRU comparison against the frozen pre-change helper."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

from hft.models import gru, training

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
source = ROOT / 'before/src__hft__models__training.py.snapshot'
function = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == 'fit_recurrent_batch')
namespace = vars(training).copy()
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
original = namespace['fit_recurrent_batch']
protocol_path = PROJECT / 'outputs/deeplob-v4-deferred-sync-20261105/experiment.py'
spec = importlib.util.spec_from_file_location('frozen_gru_protocol', protocol_path)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)
protocol.ROOT = ROOT
cfg = protocol.setup()
protocol.ROOT = ROOT / 'gru'
protocol.ROOT.mkdir(exist_ok=True)
protocol.helpers = lambda cfg: {'original': original, 'integrated': training.fit_recurrent_batch}

def model(cfg, device, initial=None):
    owner = gru.GRUModel(hidden_size=64, num_layers=1)
    owner.network.to(device).train()
    if initial is not None:
        owner.network.load_state_dict(initial)
    return owner

def execute(helper, owner, batches, optimizer, settings):
    previous = gru.fit_recurrent_batch
    gru.fit_recurrent_batch = helper
    try:
        return owner.fit_batch(batches, optimizer=optimizer, training=settings,
                               collect_predictions=True)
    finally:
        gru.fit_recurrent_batch = previous

protocol.model = model
protocol.execute = execute
paths = [source, protocol_path, Path(training.__file__), Path(gru.__file__), Path(__file__)]
manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
protocol.probe(cfg, 'cuda')
for path, digest in manifest.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
(protocol.ROOT / 'source-manifest.json').write_text(json.dumps(manifest, indent=2))
print('SOURCE HASHES VERIFIED', flush=True)

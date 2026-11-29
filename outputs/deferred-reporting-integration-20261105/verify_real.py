"""Reuse frozen benchmark protocol with old helper vs integrated production helper."""

import ast
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

from hft.models import training

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
source = ROOT / "before/src__hft__models__training.py.snapshot"
function = next(
    node
    for node in ast.parse(source.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "fit_recurrent_batch"
)
namespace = vars(training).copy()
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
original = namespace["fit_recurrent_batch"]
path = PROJECT / "outputs/deeplob-v4-deferred-sync-20261105/experiment.py"
spec = importlib.util.spec_from_file_location("frozen_protocol", path)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)
protocol.ROOT = ROOT
protocol.helpers = lambda cfg: {"original": original, "integrated": training.fit_recurrent_batch}
cfg = protocol.setup()
paths = [
    source,
    path,
    Path(training.__file__),
    PROJECT / "src/hft/models/deeplob.py",
    Path(__file__),
]
manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(ROOT / "source-manifest.json").write_text(json.dumps(manifest, indent=2))
(ROOT / "old-helper.py.snapshot").write_text(ast.unparse(function))
(ROOT / "integrated-helper.py.snapshot").write_text(inspect.getsource(training.fit_recurrent_batch))
protocol.probe(cfg, sys.argv[1])
if sys.argv[1] == "cuda":
    protocol.benchmark(cfg)
for p, digest in manifest.items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest, p
print("SOURCE HASHES VERIFIED", flush=True)

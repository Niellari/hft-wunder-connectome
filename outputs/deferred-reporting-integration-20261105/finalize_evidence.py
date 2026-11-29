"""Assemble verification evidence only after successful final test runs."""
import difflib
import hashlib
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
project = root.parent.parent
assert (root / 'full-cpu-retry.exit').read_text().strip() == '0'
cpu_log = (root / 'full-cpu-retry.log').read_text()
cuda_log = (root / 'cuda-compatible.log').read_text()
assert re.search(r'386 passed, 25 skipped', cpu_log), cpu_log[-2000:]
assert '30 passed, 67 deselected' in cuda_log
for name in ('source-manifest.json', 'gru/source-manifest.json'):
    for path, digest in json.loads((root / name).read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
probes = {}
for name in ('cpu-probe.json', 'cuda-probe.json', 'gru/cuda-probe.json'):
    report = json.loads((root / name).read_text())
    assert report['passed']
    assert all(v['exact_step_gradients_weights_adamw'] and v['exact_predictions']
               and v['exact_statistics'] for v in report['variants'].values())
    probes[name] = report
benchmark = json.loads((root / 'benchmark.json').read_text())
a, b = (benchmark['medians'][key] for key in ('original', 'integrated'))
verification = dict(
    status='passed', branch='AK_research',
    scope='CUDA-only group-scoped recurrent training reporting; CPU path preserved',
    tests=dict(cpu_passed=386, cpu_cuda_skipped=25, cuda_selection_passed=30,
               total_collected=411,
               logs=['full-cpu-retry.log', 'cuda-compatible.log', 'training-cuda.log'],
               initial_cpu_run='SIGTERM at 87%, no test failures; complete retry passed',
               red='red.log: 2 expected failures before implementation',
               green='green.log: 2 passes after implementation'),
    exact_real_data_probes=probes,
    timing=dict(events_per_pass=benchmark['events_per_pass'], repeats=3,
                baseline_median_seconds=a, integrated_median_seconds=b,
                reduction_percent=(a-b)/a*100,
                scope='paired full helper incl final flush; excludes data load, compile/warmup, outer metrics/validation/checkpoint'),
    memory=dict(measurement_scope='Two variant owners resident; benchmark.json memory_scope label inherited from original four-variant protocol',
                prediction_buffer_mib=32*20000*2*4/2**20,
                observed_peak_allocated_delta_mib=benchmark['peak_allocated_mib']['integrated']-benchmark['peak_allocated_mib']['original'],
                peak_reserved_mib=benchmark['peak_reserved_mib']),
    review='review.md: no Critical/Important; GRU proof gap closed by separate exact probe',
    source_hashes_verified=True,
    inference='No inference/ONNX code changed; existing CUDA checkpoint/export tests passed',
    git='Changes left uncommitted; existing unrelated changes preserved',
)
(root / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
(root / 'README.md').write_text(f'''# Deferred CUDA reporting integration — 2026-11-05

Implemented in `src/hft/models/training.py`: detached statistics and predictions are copied to CPU at the end of each group. CPU path, optimizer math, checks, reporting order, checkpoint schema and inference remain unchanged. No configuration switch.

## Verification

- Regression: RED 2 expected failures before implementation; GREEN 2 passes after.
- Full CPU suite: 386 passed, 25 CUDA cases skipped. Initial process received SIGTERM at 87%; complete retry exited 0.
- CUDA compatibility selection: 30 passed (includes 25 CUDA-dependent cases plus 5 CPU-compatible names).
- 411 collected cases covered across CPU and CUDA runs.
- Real DeepLOB: exact predictions/statistics and every-step parameter/gradient/AdamW hashes on CPU (one full batch) and CUDA (32 full batches), 79 updates each.
- Real GRU: same exact checks on CUDA, 32 full batches, 79 updates.
- Changed Python paths pass Ruff and formatting; git diff --check passes.
- Independent read-only review: no Critical/Important findings; missing GRU proof was added.

## Timing and memory

Short isolated paired smoke: 1,280,000 real events per pass, 3 repeats; final reporting flush included. Median {a:.6f} → {b:.6f} seconds, {(a-b)/a*100:.2f}% reduction. This measures the training helper, not whole-run speed. Data loading, warmup/compilation and outer metrics/validation/checkpoint are excluded.

For a group of 32 batches, prediction buffer is 4.88 MiB VRAM. Observed peak allocation delta: 6.19 MiB; reserved memory unchanged at 298 MiB. Two variant models were resident; the raw benchmark memory_scope label mentioning four is inherited from the old protocol. No prediction buffer when collect_predictions=False.

Detailed evidence: verification.json, benchmark.json, cpu-probe.json, cuda-probe.json, gru/cuda-probe.json, source manifests, test logs, review.md, process-evidence.
''')
plan = project / 'docs/superpowers/plans/2026-11-05-deferred-reporting.md'
plan.write_text(plan.read_text().replace('- [ ]', '- [x]'))
ledger = project / '.superpowers/sdd/2026-11-05-deferred-reporting/progress.md'
assert ledger.read_text().splitlines()[0] == '# SDD ledger — plan: docs/superpowers/plans/2026-11-05-deferred-reporting.md'
with ledger.open('a') as file:
    file.write('\nTask 2 complete: full CPU retry386 passed/25 CUDA skipped, CUDA selection30 passed; GRU exact real-data probe added after reviewer Minor finding, all79 AdamW steps/predictions/statistics exact on32 batches. Initial CPU process exited143 with no failures; repeat exited0. Source hashes verified.\nTask 3 complete: docs describe automatic CUDA scope and memory; Ruff/format/diff checks passed. Review no Critical/Important; Minor coverage gap resolved. Final choice: keep current branch and changes uncommitted per agreed task scope; no merge/push.\n')
archive = root / 'process-evidence'
archive.mkdir(exist_ok=True)
for file in ledger.parent.iterdir():
    assert file.is_file(), file
    (archive / file.name).write_bytes(file.read_bytes())
for file in ledger.parent.iterdir():
    file.unlink()
ledger.parent.rmdir()
paths = ['src/hft/models/training.py', 'tests/test_training.py', 'docs/model_workflows.md', 'README.md', 'CHANGELOG.md']
diff = []
for name in paths:
    before = (root / 'before' / (name.replace('/', '__') + '.snapshot')).read_text()
    after = (project / name).read_text()
    diff.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile='before/'+name, tofile='after/'+name))
for name in ['docs/superpowers/specs/2026-11-05-deferred-reporting-design.md', 'docs/superpowers/plans/2026-11-05-deferred-reporting.md']:
    diff.extend(difflib.unified_diff([], (project/name).read_text().splitlines(True), fromfile='/dev/null', tofile=name))
(root/'task.diff').write_text(''.join(diff))
print('Final evidence, completed plan and archived process ledger written')

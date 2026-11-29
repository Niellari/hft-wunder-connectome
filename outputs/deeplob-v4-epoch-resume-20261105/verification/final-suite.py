from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import sys
from time import perf_counter

workspace = Path(__file__).resolve().parent
files = sorted(subprocess.check_output(['rg', '--files', 'tests', '-g', 'test_*.py']).decode().splitlines())
first = ['tests/test_training_resume.py', 'tests/test_training_monitoring.py']
second = [f for f in files if f not in first]
assert set(first).isdisjoint(second) and set(first + second) == set(files)

def run(item):
    number, subset = item
    log = workspace / f'final-suite-{number}.log'
    command = [sys.executable, '-m', 'pytest', '-q', *subset, '-o', f'cache_dir={workspace}/cache-{number}', '--basetemp', str(workspace/f'tmp-{number}')]
    started = perf_counter()
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    content = log.read_text()
    last = content.strip().splitlines()[-1]
    passed = re.search(r'(\d+) passed', last)
    skipped = re.search(r'(\d+) skipped', last)
    return dict(returncode=result.returncode, command=command, files=subset, seconds=perf_counter()-started,
                passed=int(passed[1]) if passed else 0, skipped=int(skipped[1]) if skipped else 0, summary=last)

with ThreadPoolExecutor(max_workers=2) as executor:
    results = list(executor.map(run, enumerate([first,second], 1)))
report = dict(results=results, passed=sum(r['passed'] for r in results), skipped=sum(r['skipped'] for r in results), all_test_files=files)
(workspace/'final-suite-results.json').write_text(json.dumps(report,indent=2))
for result in results:
    print(result['summary'], flush=True)
print('TOTAL', report['passed'], 'passed,', report['skipped'], 'skipped', flush=True)
sys.exit(int(any(r['returncode'] for r in results)))

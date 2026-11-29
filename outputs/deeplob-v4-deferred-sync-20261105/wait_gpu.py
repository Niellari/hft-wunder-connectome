"""User requested: wait for v5 completion; never stop or signal its process."""

import argparse
import json
import subprocess
import sys
import time

from run_gpu import ROOT, gpu_pids, identity

parser = argparse.ArgumentParser()
parser.add_argument("--wait-pid", type=int, required=True)
parser.add_argument("--wait-timeout-seconds", type=int, default=3600)
args = parser.parse_args()
expected = identity(args.wait_pid)
start = time.monotonic()
while (expected is not None and identity(args.wait_pid) == expected) or gpu_pids():
    elapsed = time.monotonic() - start
    (ROOT / "queue-status.json").write_text(
        json.dumps(
            dict(
                phase="waiting_for_v5_and_idle_gpu",
                waited_seconds=elapsed,
                training_pid=args.wait_pid,
            ),
            indent=2,
        )
    )
    if elapsed > args.wait_timeout_seconds:
        raise TimeoutError("GPU did not become free within the waiting deadline")
    time.sleep(10)
print("V5 FINISHED AND GPU FREE: starting benchmark", flush=True)
(ROOT / "queue-status.json").write_text(
    json.dumps(dict(phase="benchmark_running", waited_seconds=time.monotonic() - start), indent=2)
)
result = subprocess.run([sys.executable, "-u", "-B", str(ROOT / "run_gpu.py")], check=False)
(ROOT / "queue-status.json").write_text(
    json.dumps(
        dict(
            phase="finished", returncode=result.returncode, total_seconds=time.monotonic() - start
        ),
        indent=2,
    )
)
sys.exit(result.returncode)

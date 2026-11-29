"""Run bounded GPU experiment; optional user-approved pause with resume watchdog."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def identity(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def gpu_pids():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    return {int(value.strip()) for value in output.splitlines() if value.strip()}


def resume(pid, expected):
    if pid and identity(pid) == expected:
        os.kill(pid, signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause-pid", type=int)
    parser.add_argument("--approved-pause", action="store_true")
    parser.add_argument("--watchdog", action="store_true")
    parser.add_argument("--identity")
    parser.add_argument("--seconds", type=int, default=480)
    args = parser.parse_args()
    if args.watchdog:
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline and not (ROOT / "worker-finished").exists():
            time.sleep(1)
        resume(args.pause_pid, args.identity)
        return
    if args.pause_pid and not args.approved_pause:
        parser.error("explicit approved pause is required before sending any signal")
    occupied = gpu_pids()
    if occupied - ({args.pause_pid} if args.pause_pid else set()):
        raise RuntimeError(f"GPU has other active processes: {occupied}")
    pid = args.pause_pid if args.pause_pid in occupied else None
    expected = identity(pid) if pid else None
    if (ROOT / "gpu.log").exists() or (ROOT / "worker-finished").exists():
        raise FileExistsError("GPU run evidence already exists; do not overwrite")
    watcher = worker = None
    start = time.monotonic()
    stopped = False
    result = dict(paused_pid=pid, identity=expected, deadline_seconds=args.seconds)
    try:
        if pid:
            watcher = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    "--watchdog",
                    "--pause-pid",
                    str(pid),
                    "--identity",
                    expected,
                    "--seconds",
                    str(args.seconds + 15),
                ],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if identity(pid) != expected:
                raise RuntimeError("training process identity changed")
            os.kill(pid, signal.SIGSTOP)
            stopped = True
            # Drain already queued work before measuring, without a GPU context here.
            time.sleep(2)
        environment = os.environ.copy()
        environment.update(
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            TORCHINDUCTOR_CACHE_DIR=str(ROOT / "inductor-cache"),
            TRITON_CACHE_DIR=str(ROOT / "triton-cache"),
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        with (ROOT / "gpu.log").open("w") as log:
            worker = subprocess.Popen(
                [sys.executable, "-u", "-B", str(ROOT / "experiment.py"), "gpu"],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                result["returncode"] = worker.wait(timeout=args.seconds)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait(timeout=10)
                result.update(returncode=worker.returncode, timeout=True)
        if result["returncode"] != 0:
            raise RuntimeError(f"GPU experiment failed: {result}")
    finally:
        if worker is not None and worker.poll() is None:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=10)
        if stopped:
            resume(pid, expected)
        result["elapsed_seconds"] = time.monotonic() - start
        result["training_resumed"] = bool(stopped and identity(pid) == expected)
        (ROOT / "run-result.json").write_text(json.dumps(result, indent=2))
        (ROOT / "worker-finished").touch()
        if watcher is not None:
            watcher.wait(timeout=5)


if __name__ == "__main__":
    main()

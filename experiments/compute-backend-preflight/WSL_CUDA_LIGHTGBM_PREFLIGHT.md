# WSL CUDA LightGBM preflight

Date: 2026-10-14

## Scope and outcome

This is a bounded environment preflight for LightGBM 4.7.0 with
`device_type="cuda"`.  It is not an experiment result: no F0 sample was read,
no model was built, and no train, selection, or protected-holdout rows were
accessed.  The terminal outcome is `blocked_before_build`.

The WSL2 driver path is healthy, but a CUDA compiler Toolkit is unavailable.
Within the authorized 30-minute setup budget, neither of the two justified
environment repairs produced an executable `nvcc`.  The remaining official
Toolkit installation path cannot complete within that budget at the observed
download rate and also requires a separate, much larger download.

## Verified inventory

Command:

```bash
wsl.exe -d Ubuntu -- bash -lc 'nvidia-smi; nvcc --version; python3 --version; c++ --version; cmake --version'
```

Observed in WSL2 Ubuntu 26.04.1:

| Item | Result |
| --- | --- |
| GPU | NVIDIA GeForce GTX 1650, 4096 MiB |
| WSL driver | 560.94, reported CUDA compatibility 12.6 |
| GPU activity before setup | 0 MiB / 4096 MiB, 0% utilization; only Xwayland listed |
| `nvcc` | absent |
| `/usr/local/cuda*` | absent |
| `cmake` | absent |
| Python | 3.14.4 |
| compiler | g++ 15.2.0 |
| RAM available | 7.1 GiB |

`sudo -n true` failed because interactive authentication is required.  Ubuntu
does advertise `nvidia-cuda-toolkit` 12.4.131 and `cmake` in apt, but installing
them would require that unavailable interactive authorization.  No Linux NVIDIA
driver installation was attempted.

## Repair attempts

1. `python3 -m venv ~/.venvs/hft-micro-lgbm-cuda` failed before package
   installation: this Ubuntu image lacks `ensurepip` / `python3.14-venv`.
2. A separate user-local environment was created with `virtualenv` (after the
   documented PEP 668 `--break-system-packages` flag for the user-level bootstrap).
   It installed `cmake==4.4.4`, `ninja`, `numpy==2.5.4`,
   `nvidia-cuda-nvcc-cu12==12.9.86`, `nvidia-cuda-runtime-cu12==12.9.79`, and
   `nvidia-cuda-nvrtc-cu12==12.9.86`; total environment size was 498 MiB.
   Inspection found `ptxas`, headers, NVRTC and `libcudart.so.12`, but no
   `nvcc` executable.  Therefore CMake cannot configure a `USE_CUDA=ON` source
   build from this environment.

The official LightGBM instructions require CMake, a C++ compiler and CUDA for a
Linux CUDA build, with `cmake -B build -S . -DUSE_CUDA=ON`.  The current
LightGBM installation guide also says the CUDA backend is Linux-only and uses
`device_type=cuda`.

## Why no third installation path was started

The NVIDIA 12.6.1 self-contained installer was reachable at:

```text
https://developer.download.nvidia.com/compute/cuda/12.6.1/local_installers/cuda_12.6.1_560.35.03_linux.run
```

Its reported size is 4,345,714,567 bytes.  During the isolated package install,
two representative downloads measured 521.8 KiB/s (CMake) and 298.2 KiB/s
(CUDA compiler wheel).  Even the more optimistic observed rate projects the
runfile download alone at about 2.3 hours, before extraction and build.  This
exceeds the authorized 30-minute setup limit.  It was therefore not downloaded
or run.  This also avoids any risk of accidentally selecting a driver component.

## Consequences

- CUDA LightGBM has **not** been confirmed; there is no CUDA smoke test,
  benchmark, CPU control, model artifact, or five-feature-set estimate.
- No 30 GB Parquet file or a small F0 extract was copied to WSL.  F0 preparation
  and training timings cannot be truthfully measured without a compiled CUDA
  backend.
- The prior Windows OpenCL preflight remains separate; this report does not
  reinterpret it as CUDA evidence.

## 2026-10-14 continuation: system Toolkit build

After CUDA Toolkit 12.6, CMake and GCC/G++ 13 were installed in WSL, a second
bounded preflight attempted the official LightGBM 4.7.0 source build.  The
runtime inventory was healthy: `nvidia-smi` exposed an idle GTX 1650 (0 MiB
compute use), `/usr/local/cuda-12.6/bin/nvcc --version` reported 12.6.85, and
GCC/G++ 13.4.0 were selected explicitly.  Source checkout was pinned by commit
comparison to `v4.7.0`; the Python build used the official
`build-python.sh install --cuda --no-isolation` route, with
`CUDAARCHS=75`, `CC=/usr/bin/gcc-13`, `CXX=/usr/bin/g++-13`, and
`CUDACXX=/usr/local/cuda-12.6/bin/nvcc`.

The build did not reach LightGBM compilation.  CMake's initial CUDA compiler
identification failed while compiling `CMakeCUDACompilerId.cu`: CUDA 12.6's
`crt/math_functions.h` declarations for `cospi`, `sinpi` and `rsqrt` conflict
with Ubuntu 26.04's `/usr/include/x86_64-linux-gnu/bits/mathcalls.h` exception
specifications.  This is a Toolkit/libc compatibility failure before a Python
extension or model exists, not a CPU fallback.  `lightgbm` is consequently not
importable in the isolated venv, and no CUDA smoke test, F0 sample, benchmark,
CPU control or series-time forecast can be measured truthfully.

Two bounded repairs were used: continue from the already-complete v4.7.0 source
tree after an unrelated nested benchmark-submodule network failure, then switch
from an incorrect repository-root pip target to LightGBM's official Python
build script and add its required Ninja package.  No further workaround was
started: changing the CUDA Toolkit or Ubuntu libc would exceed the requested
scope and could affect the WSL environment.  The exact terminal diagnostic and
machine-readable status are recorded in
`outputs/hft_micro/lightgbm_wsl_cuda_v2/preflight.json`.

## Reproduction after the blocker is removed

After an administrator installs a CUDA Toolkit containing `nvcc` in WSL (or a
local Toolkit is made available), use a new user-local environment and the
official source route:

```bash
python3 -m venv ~/.venvs/hft-micro-lgbm-cuda
. ~/.venvs/hft-micro-lgbm-cuda/bin/activate
git clone --recursive --branch v4.7.0 https://github.com/microsoft/LightGBM.git
cd LightGBM
cmake -B build -S . -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j4
```

Before any F0 timing, independently verify `nvcc --version`, inspect CMake's
CUDA detection, and run a `device_type="cuda"` smoke test while sampling
`nvidia-smi`.  Only then prepare a small F0 sample locally in the WSL filesystem
and time preparation, `Dataset.construct()`, 30--50 boosting rounds, and the
same-sample CPU control.

References: [LightGBM 4.7 installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html), [NVIDIA CUDA Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).

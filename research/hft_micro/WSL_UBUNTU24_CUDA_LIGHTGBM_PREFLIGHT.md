# Ubuntu 24.04 CUDA LightGBM preflight

Date: 2026-10-15

## Status

**Blocked before model compilation.** This bounded preflight used only
`wsl -d Ubuntu-24.04`; it did not use the earlier Ubuntu 26.04 environment,
read `train.parquet`, create an F0 extract, or access selection or protected
holdout data.

The CUDA toolchain itself passed the relevant CMake checks, but LightGBM 4.7.0
requires NCCL for its CUDA build and NCCL is not installed in this WSL
distribution.  No CPU fallback was attempted.

## Verified environment

| Item | Observed value |
| --- | --- |
| WSL distribution | Ubuntu 24.04.5 LTS |
| GPU | NVIDIA GeForce GTX 1650, 4,096 MiB |
| Driver / reported CUDA compatibility | 560.94 / 12.6 |
| GPU state before build | 12 MiB display use, 0% utilization, no compute process |
| CUDA Toolkit | `/usr/local/cuda-12.6`, nvcc 12.6.85 |
| CMake | 3.28.3 |
| host compiler | GCC/G++ 13.3.0 |
| Python | 3.12.3, independent venv |
| LightGBM source | tag `v4.7.0`, commit `8f7036f03627054d5a54a6f965b13f4b9ff2cb63` |

The configured build used the official `build-python.sh install --cuda
--no-isolation` path with:

```bash
CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 \
CUDACXX=/usr/local/cuda-12.6/bin/nvcc CUDAARCHS=75 \
CMAKE_ARGS="-DCUDAToolkit_ROOT=/usr/local/cuda-12.6 \
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc" \
sh ./build-python.sh install --cuda --no-isolation
```

CMake independently reported `Found CUDAToolkit` at 12.6.85 and
`The CUDA compiler identification is NVIDIA 12.6.85`; therefore this is not a
repeat of the Ubuntu 26.04 libc incompatibility and not a CPU-wheel result.

## Blocker and bounded repairs

The initial source build found a missing required source submodule,
`external_libs/fast_double_parser`. Repair 1 initialized only that top-level
submodule; nested benchmark dependencies were not fetched.

The next CMake configuration could see nvcc but not `CUDA_CUDART`. Repair 2
provided the verified Toolkit root and compiler path explicitly. That resolved
CUDA discovery. The terminal CMake error is now:

```text
Could NOT find NCCL (missing: NCCL_INCLUDE_DIR NCCL_LIBRARY)
```

NCCL is absent from the verified Ubuntu 24.04 environment. Installing it or
changing the LightGBM CUDA configuration (for example, an explicit
`USE_NCCL=OFF`) would be a further blocker repair beyond the authorized two.
Neither was attempted. CUDA, NVIDIA drivers, Windows Python, and system Linux
packages were not changed by this preflight.

## Unavailable measurements

Because the package never compiled or installed, there is no valid
`device_type="cuda"` smoke test, model, predictions, F0 read/preparation time,
Dataset construction time, 30--50 round timing, CPU control, VRAM training
measurement, or ten-fit forecast. Reporting any of these would be fabricated.

The machine-readable terminal record is
`outputs/hft_micro/lightgbm_wsl_cuda_v3/preflight.json`. Build and dependency
logs remain under `~/hft-micro-lgbm-cuda-2404/` in Ubuntu 24.04.

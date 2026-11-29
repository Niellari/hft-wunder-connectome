#!/usr/bin/env bash
cd /home/andrey/Documents/wunder-connectome || exit 1
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /home/andrey/.cache/connectome-boosting-py312/bin/python -u outputs/boosting-v1-a192-512x1024-cuda-20261105/run.py > outputs/boosting-v1-a192-512x1024-cuda-20261105/run.log 2>&1
result=$?
printf '%s\n' "$result" > outputs/boosting-v1-a192-512x1024-cuda-20261105/exit-code.txt
exit "$result"

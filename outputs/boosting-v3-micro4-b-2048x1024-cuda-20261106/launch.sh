#!/usr/bin/env bash
cd /home/andrey/Documents/wunder-connectome || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/home/andrey/.cache/connectome-tools/uv run --no-project -- /home/andrey/.cache/connectome-boosting-py312/bin/python -u /home/andrey/Documents/wunder-connectome/outputs/boosting-v3-micro4-b-2048x1024-cuda-20261106/run.py > /home/andrey/Documents/wunder-connectome/outputs/boosting-v3-micro4-b-2048x1024-cuda-20261106/run.log 2>&1
result=$?
printf '%s\n' "$result" > /home/andrey/Documents/wunder-connectome/outputs/boosting-v3-micro4-b-2048x1024-cuda-20261106/exit-code.txt
exit "$result"

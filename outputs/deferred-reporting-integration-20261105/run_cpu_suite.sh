#!/usr/bin/env bash
cd /home/andrey/Documents/wunder-connectome || exit 1
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/andrey/.cache/connectome-tools/uv run --no-project --python /home/andrey/.cache/connectome-v4-py311/bin/python python -B -m pytest -q --durations=10 > outputs/deferred-reporting-integration-20261105/full-cpu-retry.log 2>&1
result=$?
printf '%s\n' "$result" > outputs/deferred-reporting-integration-20261105/full-cpu-retry.exit
exit "$result"

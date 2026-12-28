#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for program in diffusion limits directions sweep test_cases extras transfer auto metric memory verify demo
do
    echo "Running $program"
    python "$program.py"
done

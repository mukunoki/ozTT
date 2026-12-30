#!/usr/bin/env bash
set -euo pipefail
d=$1
p=studies/practical
t=$p/wide/retune
bash "$d/host.sh" g++-12 -std=gnu++20 -O3 -march=native -fopenmp -ffp-contract=off -Isrc -DPAPER_OPENBLAS \
    "$t/check.cpp" "$p/bounds.cpp" -o /trial/check_retune -lopenblas -lquadmath
python3 -B "$t/watch.py" "$@"

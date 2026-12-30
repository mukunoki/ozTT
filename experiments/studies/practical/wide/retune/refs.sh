#!/usr/bin/env bash
set -euo pipefail
d=$1
p=studies/practical
t=$p/wide/retune
mkdir -p "$d"
cp "$p/host.sh" "$d/"
bash "$d/host.sh" g++-12 -O3 -std=gnu++20 -march=native -ffp-contract=off -fopenmp -Isrc \
    "$t/reference.cpp" -o /trial/makeref
python3 -B "$t/device.py" --references "$@"

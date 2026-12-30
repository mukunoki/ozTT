#!/usr/bin/env bash
# CPU-only tests of the elementwise accuracy checker with GNU C++.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p generated
d=$(mktemp -d generated/bounds.XXXXXXXX)
g++ -std=gnu++20 -O2 -fopenmp -ffp-contract=off -Isrc \
    studies/practical/{test_bounds,bounds}.cpp -o "$d/test_bounds" -lquadmath
OMP_NUM_THREADS=2 "$d/test_bounds"
echo "Elementwise bound tests passed."

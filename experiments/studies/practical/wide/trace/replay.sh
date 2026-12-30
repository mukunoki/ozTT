#!/usr/bin/env bash
# Run from the repository root. No device or TT-Metalium needed for replay.
set -euo pipefail
p=studies/practical
t=$p/wide/trace
mkdir -p generated
d=$(mktemp -d generated/trace.XXXXXXXX)
echo "Working directory $d" >&2
cp "$p/host.sh" "$d/"
for mode in six5 raised zero twosum fine norm; do
    python3 -B "$p/drivers.py" "$d" "$mode" --headers-only
    bash "$d/host.sh" g++-12 -std=gnu++20 -O2 -ffp-contract=off -I"/trial/$mode" -Isrc -Itools -I. \
        "$t/crt.cpp" -o "/trial/crt-$mode" -lquadmath
done
bash "$d/host.sh" g++-12 -std=gnu++20 -O2 -ffp-contract=off -I/trial/six5 -Isrc -Itools -I. \
    "$t/split.cpp" -o /trial/split -lquadmath
python3 -B "$t/analyze.py" "$d"

#!/usr/bin/env bash
# Reuse the headers of the two private drivers built by build.sh DIR wide.
set -euo pipefail
d=$1
for mode in grid fine; do
    bash "$d/host.sh" g++-12 -std=gnu++20 -O2 -ffp-contract=off -I"/trial/$mode" -Isrc -Itools -I. \
        studies/practical/wide/replay.cpp -o "/trial/replay_$mode" -lquadmath
    bash "$d/host.sh" env OZ_PHI=8 "/trial/replay_$mode" "$mode"
done

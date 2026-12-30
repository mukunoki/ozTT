#!/usr/bin/env bash
# Keep src, scripts, the original binaries and their checksums untouched.
set -euo pipefail
p=studies/practical
d=$1
mkdir -p "$d"
cp "$p/host.sh" "$d/"
sha256sum --check --status results/src.sha256 generated/binaries.sha256
bash "$d/host.sh" g++-12 -std=gnu++20 -O3 -march=native -fopenmp -ffp-contract=off -Isrc -DPAPER_OPENBLAS \
    "$p"/{check,bounds}.cpp -o /trial/check -lopenblas -lquadmath
case ${2:-seeds} in
    seeds) bash "$p/drivers.sh" "$d" ;;
    wide)
        for mode in extended six six5 grid shift twosum fine norm; do
            bash "$p/drivers.sh" "$d" "$mode"
        done
        bash "$d/host.sh" g++-12 -std=gnu++20 -O2 -ffp-contract=off -I/trial/norm -Isrc -Itools -I. \
            "$p/wide/check_grid.cpp" -o /trial/check_grid -lquadmath
        ;;
    *) echo "Usage: bash $p/build.sh generated/DIR [seeds|wide]" >&2; exit 2 ;;
esac

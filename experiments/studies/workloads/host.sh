#!/usr/bin/env bash
# Host only. Run after the device benchmarks to avoid concurrent CPU load.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
cd "$root"
. scripts/provenance.sh
sha256sum --check --status ../study.sha256
sha256sum --check --status ../src.sha256
mount=(-v "$root:/home/user/tt" -v "$here:/code:ro" -w /home/user/tt )
podman run --rm "${mount[@]}" -e OMP_NUM_THREADS=16 -e TT_METAL_RUNTIME_ROOT=/tt-metal -e TT_METAL_HOME=/tt-metal \
    -e ARCH_NAME=blackhole -v "$PROV_METAL_SRC:/tt-metal:ro" "$PROV_IMAGE" bash /code/compare.sh plan
ref_image=localhost/ttgemm-dgemmref:latest
if ! podman image exists "$ref_image"; then
    ref_image="localhost/ttgemm-dgemmref:df-$(sha256sum scripts/Dockerfile.dgemmref | cut -c1-12)"
fi
podman run --rm "${mount[@]}" -e OMP_NUM_THREADS=8 -e OPENBLAS_CORETYPE=SkylakeX -e OPENBLAS_NUM_THREADS=8 "$ref_image" \
    bash -ec 'g++-12 -std=gnu++20 -fopenmp -O3 -march=native -ffp-contract=off -Isrc /code/blas.cpp -lopenblas -lquadmath -o cpu
              taskset -c 0-7 bash /code/compare.sh cpu'

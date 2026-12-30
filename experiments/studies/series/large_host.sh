#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1/run"
. scripts/provenance.sh
. scripts/device_lock.sh
device_lock
sha256sum --check --status ../study.sha256
sha256sum --check --status ../src.sha256
mkdir -p ../log
mount=(-v "$PWD:/home/user/tt" -v "$here/../workloads:/code:ro" -w /home/user/tt)
for scheme in II I; do
    opts="OZ2_FP64=1 ./study2 14080 14080 14080 24 1 3"
    if [[ $scheme == I ]]; then opts="OZ_FP64=1 ./study1 14080 14080 14080 10 9 1 3"; fi
    echo "$(date -Is) plan $scheme"
    podman run --rm "${mount[@]}" -e OMP_NUM_THREADS=16 -e TT_METAL_RUNTIME_ROOT=/tt-metal \
        -e TT_METAL_HOME=/tt-metal -e ARCH_NAME=blackhole -v "$PROV_METAL_SRC:/tt-metal:ro" \
        "$PROV_IMAGE" env PAPER_PLAN_ONLY=1 OZ_NOVERIFY=1 OZ_PHI=4 $opts > "../log/plan-$scheme.log"
    grep '^HOST,' "../log/plan-$scheme.log"
done
echo "$(date -Is) CPU"
podman run --rm "${mount[@]}" -e OMP_NUM_THREADS=8 -e OPENBLAS_CORETYPE=SkylakeX -e OPENBLAS_NUM_THREADS=8 \
    localhost/ttgemm-dgemmref:latest bash -ec '
    g++-12 -std=gnu++20 -fopenmp -O3 -march=native -ffp-contract=off -Isrc /code/blas.cpp -lopenblas -lquadmath -o large_cpu
    OZ_PHI=4 taskset -c 0-7 ./large_cpu 14080' > ../log/large-cpu.log
grep '^BASELINE,' ../log/large-cpu.log
echo "$(date -Is) done"

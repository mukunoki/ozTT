#!/usr/bin/env bash
# Usage: bash gpu.sh CUDA_ROOT NEW_OUT [native|both] [--build-only]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$here/../../src")
cuda=$(realpath "$1")
out=$(realpath -m "$2")
mode=${3:-native}
[[ "$mode" == native || "$mode" == both ]] || exit 2
[[ $# -le 4 && ( $# -lt 4 || $4 == --build-only ) ]] || exit 2
# Ignore inherited overrides when timing the two explicit math policies.
for v in ${!CUBLAS_@} ${!OZ_@} PAPER_CASE PAPER_CHECK_INPUTS; do unset "$v"; done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
archive=${GPU_BIKE_ARCHIVE:-"$here/bike.zip"}
mkdir "$out"
if [[ -f "$archive" ]]; then cp "$archive" "$out/bike.zip"; fi
cd "$out"
python3 -B "$here/prepare.py" . --inputs-only

build() {
    g++ -std=gnu++20 -O3 -march=native -ffp-contract=off -fopenmp -I"$src" \
      -DUSE_CUBLAS "$@" -I"$cuda/include" "$here/blas.cpp" -L"$cuda/lib64" \
      -Wl,-rpath,"$cuda/lib64" -lcublas -lcudart -lquadmath -o gpu
    sha256sum gpu inputs.hpp bike.txt "$here"/{blas.cpp,compare.sh,gpu.sh} \
      "$src"/common/*.hpp > gpu.sha256
}
build
if [[ $mode == both ]]; then
    mkdir adp
    (cd adp; cp ../{bike.txt,inputs.hpp} .; build -DPAPER_REQUEST_ADP)
fi
if [[ ${4:-} == --build-only ]]; then
    echo "Build only. No GPU measurements."
    exit 0
fi
nvidia-smi > device.txt
python3 -B "$here/results.py" --check-gpu-inputs ./gpu
export CUBLAS_EMULATE_DOUBLE_PRECISION=0
bash "$here/compare.sh" gpu
python3 -B "$here/results.py" --gpu log
if [[ $mode == both ]]; then
    unset CUBLAS_EMULATE_DOUBLE_PRECISION
    (cd adp; bash "$here/compare.sh" gpu)
    python3 -B "$here/results.py" --gpu log --gpu-adp adp/log
fi

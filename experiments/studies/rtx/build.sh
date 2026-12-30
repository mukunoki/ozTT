#!/usr/bin/env bash
# Usage: bash build.sh CUDA_ROOT NEW_DIR native|adp|gemmul8 [GEMMUL8_DIR]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
cuda=$(realpath "${1:?CUDA toolkit root}")
out=$(realpath -m "${2:?new build directory}")
mode=${3:?native, adp or gemmul8}
mkdir "$out"
cd "$out"
extra=()
defines=()
bounds=()
if [[ ${PRACTICAL_BUILD:-0} == 1 ]]; then
    defines=(-DPAPER_BOUNDS)
    g++ -std=gnu++20 -O3 -march=native -ffp-contract=off -fopenmp -I"$root/src" \
        -c "$here/../practical/bounds.cpp" -o bounds.o
    bounds=(bounds.o)
fi
case "$mode" in
    native) ;;
    adp) extra=(-DPAPER_REQUEST_ADP) ;;
    gemmul8)
        lib=$(realpath "${4:?absolute GEMMul8 directory}")
        rev=a94ac1c3d3b0d0e03d9613be2689a93a4c8c9239
        [[ $(git -C "$lib" rev-parse HEAD) == "$rev" ]]
        git -C "$lib" diff --exit-code HEAD --quiet
        arch=${GPU_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id="${CUDA_VISIBLE_DEVICES:-0}" | tr -d '. ')}
        [[ $arch =~ ^[0-9]+$ ]]
        make -C "$lib" -j"${JOBS:-4}" BACKEND=cuda CUDA_PATH="$cuda" GPU_ARCH="$arch" \
            OPS=gemm OZ2_BACKENDS="INT8 FP8" PROFILE=off lib/libgemmul8.a
        "$cuda/bin/nvcc" -std=c++20 -O3 "${defines[@]}" -arch="sm_$arch" -I"$lib/include" -I"$root/src" \
            -Xcompiler=-march=native,-ffp-contract=off,-fopenmp -c "$here/gemmul8.cu" -o measure.o
        ;;
    *) echo "unsupported method: $mode" >&2; exit 2 ;;
esac
if [[ $mode == gemmul8 ]]; then
    inputs=(measure.o "$lib/lib/libgemmul8.a")
else
    inputs=("-DUSE_CUBLAS" "${defines[@]}" "${extra[@]}" -I"$root/src" -I"$cuda/include" "$here/../workloads/blas.cpp")
fi
g++ -std=gnu++20 -O3 -march=native -ffp-contract=off -fopenmp "${inputs[@]}" \
    "${bounds[@]}" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcublas -lcublasLt -lcudart -lquadmath -ldl -o measure
{
    echo "$mode"
    git -C "$root" rev-parse HEAD
    g++ -dumpfullversion
    "$cuda/bin/nvcc" --version
    if [[ $mode == gemmul8 ]]; then
        echo "GEMMul8 $rev sm_$arch OPS=gemm INT8 FP8 PROFILE=off"
        (cd "$lib" && sha256sum lib/libgemmul8.a)
    fi
    if [[ ${PRACTICAL_BUILD:-0} == 1 ]]; then
        sha256sum "$here"/../practical/{bounds.cpp,bounds.hpp,gpu_inputs.hpp} |sed 's| .*/|  |'
    fi
    sha256sum measure
    cd "$root"
    sha256sum studies/rtx/{build.sh,gemmul8.cu,run.py} \
        studies/workloads/{inputs.hpp,blas.cpp,results.csv} src/common/*.hpp
} > build.txt

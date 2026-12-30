#!/bin/bash
set -eu
d=$(dirname "$0")
podman run --rm --network=none -v "$PWD:/repo:ro" -v "$PWD/$d:/trial" -w /repo -e OPENBLAS_CORETYPE=SkylakeX -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 localhost/ttgemm-dgemmref:latest "$@"

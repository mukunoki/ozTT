#!/usr/bin/env bash
# Additional N=14080 nonuniform input, using the matching workloads/build.sh snapshot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../workloads/device.sh" "$1" 14080
sha256sum --check --status ../study.sha256
common="env OZ_TIME_WHOLE=1 OZ_TIMING=steady OZ_MIN_BITS=1 OZ_PHI=4"
measure large-II "$common OZ2_FP64=1 ./study2 14080 14080 14080 24 1 3"
measure large-I "$common OZ_FP64=1 ./study1 14080 14080 14080 10 9 1 3"
verify_build
sha256sum --check --status ../study.sha256
echo "DONE $(date -Is)"

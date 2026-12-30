#!/usr/bin/env bash
# Usage: sweep.sh SNAPSHOT [N]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/device.sh"
for phi in 0.5 1 2 4 8; do
    common="env OZ_TIME_WHOLE=1 OZ_TIMING=steady OZ_MIN_BITS=1 OZ_PHI=$phi"
    measure "auto-$n-II-$phi" "$common OZ2_FP64=1 ./src/build/ozaki2_bfp8 $n $n $n 24 1 3"
    measure "auto-$n-I-$phi" "$common OZ_FP64=1 ./src/build/ozaki1_bfp8 $n $n $n 10 9 1 3"
done
verify_build
echo "DONE $(date -Iseconds)"

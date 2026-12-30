#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Use the same start-temperature, warm-up and verification rules as sweep.sh.
source "$here/device.sh"
sha256sum --check --status ../study.sha256
for case in bike cancel; do
    common="env OZ_TIME_WHOLE=1 OZ_TIMING=steady OZ_MIN_BITS=1 PAPER_CASE=$case"
    measure "auto-3520-II-$case" "$common OZ2_FP64=1 ./study2 3520 3520 3520 24 1 3"
    measure "auto-3520-I-$case" "$common OZ_FP64=1 ./study1 3520 3520 3520 10 9 1 3"
done
sha256sum --check --status ../study.sha256
verify_build
echo "DONE $(date -Iseconds)"

#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/device.sh"
sha256sum --check --status ../study.sha256
common="env OZ_TIME_WHOLE=1 OZ_TIMING=steady OZ_MIN_BITS=1 PAPER_CASE=positive"
measure fixed-8192-II-positive "$common ./study2 8192 8192 8192 24 1 3"
measure fixed-8192-I-positive "$common ./study1 8192 8192 8192 10 9 1 3"
sha256sum --check --status ../study.sha256
verify_build
echo "DONE $(date -Iseconds)"

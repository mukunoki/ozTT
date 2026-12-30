#!/usr/bin/env bash
# Run the 48 uniform cases against a frozen snapshot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/workloads/device.sh" "${1:?Usage: measure.sh SNAPSHOT}"
echo $$ > "$root/measure.pid"
echo "pid=$$ start $(date -Iseconds)"
source scripts/routes.sh

run_case() {
    local cmd stages=whole
    cmd="env OZ_TIME_WHOLE=1 OZ_TIMING=steady $(routes_row_cmd "$N" 1 3)"
    if [[ $N == 14080 ]]; then stages=whole,gemm; fi
    # routes_each_in checks the route table but ignores callback return codes.
    measure "$r_key-$N" "$cmd" "$stages" || exit 2
}

for N in 3520 7040 14080; do
    routes_each_in "$OZ_MEAS_ORDER" run_case || exit 2
done
verify_build
echo "DONE $(date -Iseconds)"

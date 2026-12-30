#!/usr/bin/env bash
# Fig. 6: fixed Ozaki I at the p=12, L=11 plan selected for phi=4, seed 7.
# Run the existing host1 binary, with no selector in any of the timed calls.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../workloads/device.sh" "$1" 14080
sha256sum -c --status ../host.sha256
cmp host.hpp "$here/host.hpp"
for proc in 1 2 3 4; do
    log="../log/fixed-I-$proc.log"
    if [[ ! -s $log ]]; then
        temp_mC=$(python3 -B "$temperature_script") || exit 2
        echo "$(date -Is) fixed I $proc"
        cmd="env OZ_NOVERIFY=1 OZ_TIME_WHOLE=1 OZ_TIMING=cold OZ_PHI=4 ./host1 14080 14080 14080 12 11 1 1"
        echo "start=$(date -Is) temp_mC=$temp_mC" > "$log"
        echo "$cmd" >> "$log"
        ./scripts/run.sh "$cmd" >>"$log" 2>&1
    fi
    grep -q '^WHOLE-CHECK,identical=1,filled=1,sentinel=1,post_timing=1,counts=1' "$log"
    grep -q '^CONFIG,.*p=12,L=11,npairs=78,.*input=phi:4,seed=7,.*auto_p=0,' "$log"
    grep -q '^OUTPUT,round=2,' "$log"
    grep '^HOSTRUN,' "$log"
done
verify_build
sha256sum -c --status ../host.sha256

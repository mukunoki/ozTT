#!/usr/bin/env bash
# Run serially with the other two scripts, including all CPU measurements.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../workloads/device.sh" "$1" 3520
sha256sum -c --status ../series.sha256
for kind in tt cpu; do
    for case in 4 8 power; do
        input=()
        if [[ $case != power ]]; then input=("OZ_PHI=$case"); fi
        log="../log/$kind-$case.log"
        if [[ -s $log ]]; then
            grep -q '^ITEM,.*round=2,i=4,' "$log" || exit 1
            continue
        fi
        temp_mC=$(python3 -B "$temperature_script") || exit 2
        echo "$(date -Is) $kind $case"
        echo "start=$(date -Is) temp_mC=$temp_mC" > "$log"
        if [[ $kind == tt ]]; then
            ./scripts/run.sh "env OZ_TIME_WHOLE=1 OZ2_FP64=1 ${input[*]} ./series2" >>"$log" 2>&1
        else
            podman run --rm -v "$PWD:/home/user/tt" -w /home/user/tt -e OMP_NUM_THREADS=8 \
                -e OPENBLAS_CORETYPE=SkylakeX -e OPENBLAS_NUM_THREADS=8 localhost/ttgemm-dgemmref:latest \
                env "${input[@]}" taskset -c 0-7 ./series_cpu >>"$log" 2>&1
        fi
        grep '^BATCH,' "$log"
    done
done
sha256sum -c --status ../series.sha256
verify_build
echo "$(date -Is) done"

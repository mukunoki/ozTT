#!/usr/bin/env bash
# Warmed, serial row-major FP64 host -> host, using a prepared device program.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../workloads/device.sh" "$1" 14080
sha256sum -c --status ../host.sha256
# Keep the initial run. For the close comparison also measure two more
# pairs in reversed then original order, each in a separate process.
for tag in 4-II 4-I 4-cpu uniform-cpu uniform-I uniform-II 4-cpu.2 4-II.2 4-II.3 4-cpu.3; do
    job=${tag%.*}
    log="../log/$tag.log"
    if [[ -s $log ]]; then
        grep -q '^OUTPUT,round=2,' "$log" || exit 1
        continue
    fi
    kind=${job#*-}
    phi=()
    auto=
    if [[ $job == 4-* ]]; then
        phi=(OZ_PHI=4)
        if [[ $kind == I ]]; then auto=OZ_FP64=1; else auto=OZ2_FP64=1; fi
    fi
    temp_mC=$(python3 -B "$temperature_script") || exit 2
    echo "$(date -Is) $tag"
    echo "start=$(date -Is) temp_mC=$temp_mC" > "$log"
    if [[ $kind == cpu ]]; then
        podman run --rm -v "$PWD:/home/user/tt" -w /home/user/tt -e OMP_NUM_THREADS=8 \
            -e OPENBLAS_CORETYPE=SkylakeX -e OPENBLAS_NUM_THREADS=8 localhost/ttgemm-dgemmref:latest \
            env "${phi[@]}" taskset -c 0-7 ./host_cpu >>"$log" 2>&1
    else
        exe="./host2 14080 14080 14080 24 1 1"
        if [[ $kind == I ]]; then exe="./host1 14080 14080 14080 10 9 1 1"; fi
        cmd="env OZ_NOVERIFY=1 OZ_TIME_WHOLE=1 OZ_TIMING=cold ${phi[*]} $auto $exe"
        echo "$cmd" >> "$log"
        ./scripts/run.sh "$cmd" >>"$log" 2>&1
        grep -q '^WHOLE-CHECK,identical=1,filled=1,sentinel=1,post_timing=1,counts=1' "$log"
    fi
    grep -q '^OUTPUT,round=2,' "$log"
    grep '^HOSTRUN,' "$log"
done
verify_build
sha256sum -c --status ../host.sha256
echo "$(date -Is) done"

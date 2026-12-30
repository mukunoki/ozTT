#!/usr/bin/env bash
# Prerequisite: series/build.sh ran in the same snapshot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../workloads/device.sh" "$1" 3520
. scripts/provenance.sh
sha256sum -c --status ../series.sha256
cmp series.cpp "$here/../series/series.cpp"
python3 -B "$here/holdout.py"
mount=(-v "$PWD:/home/user/tt")
podman run --rm "${mount[@]}" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -w /home/user/tt/src "$PROV_IMAGE" python3 -c '
import shlex, subprocess
name="build/ozaki2_bfp8"
cmd=shlex.split(open(name+".cmd").read().splitlines()[1])
cmd[cmd.index("ozaki2/ozaki2_main.cpp")]="../holdout.cpp"
cmd=[s.replace(name,"../holdout2") for s in cmd]
subprocess.run(cmd,check=True)'
podman run --rm "${mount[@]}" -w /home/user/tt localhost/ttgemm-dgemmref:latest \
    g++-12 -DSERIES_CPU -std=gnu++20 -fopenmp -O3 -march=native -ffp-contract=off -Isrc \
    holdout.cpp -lopenblas -lquadmath -o holdout_cpu
sha256sum holdout2 holdout_cpu holdout.cpp series_driver.hpp series_whole.hpp > ../holdout.sha256
for kind in tt cpu; do
    for phi in 4 8; do
        log="../log/new-$kind-$phi.log"
        if [[ -s $log ]]; then
            grep -q '^ITEM,.*round=2,i=4,' "$log" || exit 1
            continue
        fi
        temp_mC=$(python3 -B "$temperature_script") || exit 2
        echo "$(date -Is) $kind $phi"
        echo "start=$(date -Is) temp_mC=$temp_mC" > "$log"
        if [[ $kind == tt ]]; then
            ./scripts/run.sh "env OZ_TIME_WHOLE=1 OZ2_FP64=1 OZ_PHI=$phi ./holdout2" >>"$log" 2>&1
        else
            podman run --rm "${mount[@]}" -w /home/user/tt -e OMP_NUM_THREADS=8 \
                -e OPENBLAS_CORETYPE=SkylakeX -e OPENBLAS_NUM_THREADS=8 localhost/ttgemm-dgemmref:latest \
                env OZ_PHI="$phi" taskset -c 0-7 ./holdout_cpu >>"$log" 2>&1
        fi
        grep '^BATCH,' "$log"
    done
done
sha256sum -c --status ../holdout.sha256
verify_build
echo "$(date -Is) done"

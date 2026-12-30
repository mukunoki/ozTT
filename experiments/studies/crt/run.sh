#!/usr/bin/env bash
# Measure the same residue products with either CRT reconstruction path.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$(realpath "${1:?usage: run.sh SNAPSHOT [3520|14080|cal|all]}")/run"
source scripts/device_lock.sh
device_lock
check_build() {
    for manifest in src.sha256 binaries.sha256; do
        if [[ $manifest == src.sha256 ]]; then
            cmp "../$manifest" "$here/../../results/$manifest"
        else
            cmp "../$manifest" "generated/$manifest"
        fi
        sha256sum --check --status "../$manifest"
    done
}
check_build
mkdir -p ../crt
echo "pid=$$ start=$(date -Is)"
measure() {
    local n=$1 phi=$2 passes=$3 stem log cmd i
    stem=../crt/n$n-p$passes
    if [[ -s $stem.ok ]]; then return; fi
    cmd="env OZ_TIME_WHOLE=1 OZ_TIMING=steady OZ_MIN_BITS=1 OZ_PHI=$phi OZ2_FP64=1 OZ2_PASSES=$passes ./src/build/ozaki2_bfp8 $n $n $n 24 1 3"
    for i in 1 2 3; do
        log=$stem-$i.log
        [[ ! -e $log ]] || continue
        temp_mC=$(python3 -B "$here/../temperature.py") || exit 2
        echo "$(date -Is) $log"
        echo "$cmd" > "$log"
        echo "start=$(date -Is) temp_mC=$temp_mC" >> "$log"
        ./scripts/run.sh "$cmd" >> "$log" 2>&1 || { tail -10 "$log"; exit 1; }
        grep -E '^RESULT,|^  recon pass|^WHOLE-PIPELINE' "$log"
        if PYTHONPATH=scripts python3 -B - "$log" <<'PY'
from lib.oz_logs import timing_reasons
from pathlib import Path
import sys
s = Path(sys.argv[1]).read_text()
issues = timing_reasons(s, legacy=False, stages=["recon", "whole"])
print(issues or "PASS")
sys.exit(int(bool(issues)))
PY
        then
            basename "$log" > "$stem.ok"
            return
        fi
    done
    echo "No valid timing for $stem" >&2
    exit 1
}
calibrate() {
    local phi passes log cmd
    # Calibration uses accuracy only. No cold times enter the tables.
    for phi in 4 8; do
        for passes in 1 2; do
            log=../crt/cal-$phi-p$passes.log
            if [[ -f $log ]]; then
                grep -q '^VERIFY,ozaki2_full,pass$' "$log" || exit 1
                continue
            fi
            cmd="env OZ_PHI=$phi OZ2_FP64=1 OZ2_PASSES=$passes OZ_MIN_BITS=1 ./src/build/ozaki2_bfp8 4096 4096 4096 24 1 1"
            echo "$cmd" > "$log"
            ./scripts/run.sh "$cmd" >> "$log" 2>&1 || { tail -8 "$log"; exit 1; }
            grep -E '^CHECKSUM|^VERIFY,' "$log"
        done
    done
}
case "${2:-all}" in
    3520|14080|cal|all) ;;
    *) exit 2 ;;
esac
case "${2:-all}" in 3520|all) measure 3520 8 1; measure 3520 8 2 ;; esac
case "${2:-all}" in 14080|all) measure 14080 4 2; measure 14080 4 1 ;; esac
case "${2:-all}" in cal|all) calibrate ;; esac
check_build
date -Is

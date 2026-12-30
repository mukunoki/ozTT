#!/usr/bin/env bash
# Usage: bash ablate.sh SNAPSHOT ROUND. See docs/experiments.md.
set -euo pipefail
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
round=${2:-1}
cd "$root/run"
source scripts/device_lock.sh
device_lock
mkdir -p ../ablation
check_build() {
    sha256sum --check --status ../src.sha256
    cmp ../binaries.sha256 generated/binaries.sha256
    sha256sum --check --status ../binaries.sha256
}
check_build
echo $$ > "../ablation/batch-$round.pid"
case "$round" in
  1) order=(full horner fuse mid res16 crt fp64 plain) ;;
  2) order=(plain fp64 crt res16 mid fuse horner full) ;;
  3) order=(mid res16 horner full plain fp64 fuse crt) ;;
  *) exit 2 ;;
esac
for mode in "${order[@]}"; do
    case "$mode" in
        full)   flag= ;;
        plain)  flag="OZ2_NO_FUSE_COMPOSE=1 OZ2_NO_MID_FOLD=1" ;;
        horner) flag=OZ2_NO_HORNER=1 ;;
        fuse)   flag=OZ2_NO_FUSE_COMPOSE=1 ;;
        mid)    flag=OZ2_NO_MID_FOLD=1 ;;
        res16)  flag=OZ2_NO_RES16=1 ;;
        crt)    flag=OZ2_NO_CRT_FAST=1 ;;
        fp64)   flag=OZ_NO_SFPU_ASM=1 ;;
    esac
    cmd="env OZ_NOVERIFY=1 OZ_TIME_WHOLE=1 OZ_TIMING=steady ${flag:+$flag }./src/build/ozaki2_bfp8 14080 14080 14080 24 1 3"
    stem=../ablation/r$round-$mode
    [[ ! -s $stem.ok ]] || continue
    for i in 1 2 3; do
        log=$stem-$i.log
        [[ ! -e $log ]] || continue
        temp_mC=$(python3 -B "$here/../temperature.py") || exit 2
        echo "$(date -Is) $log"
        echo "$cmd" > "$log"
        echo "start=$(date -Is) temp_mC=$temp_mC" >> "$log"
        if ! ./scripts/run.sh "$cmd" >> "$log" 2>&1; then
            tail -10 "$log" | cut -c1-180
            exit 1
        fi
        grep '^WHOLE-PIPELINE' "$log"
        if PYTHONPATH=scripts python3 -B - "$log" <<'PY'
from lib.oz_logs import timing_reasons
from pathlib import Path
import sys
s = Path(sys.argv[1]).read_text()
if "chash=77a3970ad4b0e732" not in s or "WHOLE-CHECK,identical=1,filled=1,sentinel=1,post_timing=1,counts=1" not in s:
    sys.exit("check output against Dot2-verified v3 run")
issues = timing_reasons(s, legacy=False, stages=["whole","gemm"])
print(issues or "PASS")
sys.exit(int(bool(issues)))
PY
        then
            basename "$log" > "$stem.ok"
            break
        fi
    done
    [[ -s $stem.ok ]] || exit 1
done
check_build
echo "$(date -Is) completed round $round"

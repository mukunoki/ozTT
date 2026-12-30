#!/usr/bin/env bash
# bash repeat.sh SNAPSHOT [II|I|FP8] [round]
set -euo pipefail
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
cd "$root/run"
source scripts/device_lock.sh
device_lock
mkdir -p ../phase
check_build() {
    cmp ../src.sha256 "$here/../../results/src.sha256"
    cmp ../binaries.sha256 generated/binaries.sha256
    sha256sum --check --status ../src.sha256
    sha256sum --check --status ../binaries.sha256
}
check_build
echo "pid $$ at $(date -Is)"
rounds=(1 2 3)
if [[ -n ${3:-} ]]; then rounds=("$3"); fi
for round in "${rounds[@]}"; do
    case "${2:-II}:$round" in
      II:1|II:3) order=(fp16 bf16) ;;
      II:2)      order=(bf16 fp16) ;;
      I:1|I:3)   order=(lreg tile) ;;
      I:2)       order=(tile lreg) ;;
      FP8:[123]) order=(fp8) ;;
      *) exit 2 ;;
    esac
    for fmt in "${order[@]}"; do
        stem=../phase/r$round-$fmt
        [[ ! -s $stem.ok ]] || continue
        cmd="env OZ_NOVERIFY=1 OZ_TIME_WHOLE=1 OZ_TIMING=steady"
        if [[ $fmt == tile || $fmt == lreg ]]; then
            if [[ $fmt == tile ]]; then cmd+=" OZ_NO_LREG=1"; fi
            cmd+=" ./src/build/ozaki1_bfp8 14080 14080 14080 10 9 1 3"
            hash=0673560fa5a5f436
        elif [[ $fmt == fp8 ]]; then
            cmd+=" OZ_TELEM_TRACE=1 ./src/build/ozaki2_fp8 14080 14080 14080 14 1 3"
            hash=827b001c6e0fc630
        else
            cmd+=" OZ_TELEM_TRACE=1 ./src/build/ozaki2_$fmt 14080 14080 14080 24 1 3"
            hash=77a3970ad4b0e732
        fi
        for i in 1 2 3; do
            log=$stem-$i.log
            [[ ! -e $log ]] || continue
            temp_mC=$(python3 -B "$here/../temperature.py") || exit 2
            echo "$(date -Is) $log"
            echo "$cmd" > "$log"
            echo "start=$(date -Is) temp_mC=$temp_mC" >> "$log"
            ./scripts/run.sh "$cmd" >> "$log" 2>&1 || { tail -8 "$log"; exit 1; }
            grep -E '^WHOLE-PIPELINE|^  (30|37) GEMMs|^DRAM->DRAM' "$log"
            if PYTHONPATH=scripts python3 -B - "$log" "$hash" <<'PY'
from lib.oz_logs import timing_reasons
from pathlib import Path
import sys
s = Path(sys.argv[1]).read_text()
if (f"chash={sys.argv[2]}" not in s or
    "WHOLE-CHECK,identical=1,filled=1,sentinel=1,post_timing=1,counts=1" not in s):
    sys.exit("Output or schedule mismatch")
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
done
check_build
date -Is

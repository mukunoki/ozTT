#!/usr/bin/env bash
# Source this file with SNAPSHOT [N]. The snapshot contains run/{src,scripts,tools} and
# the two SHA-256 manifests from the main measurement. Never touch the originals.
set -euo pipefail
temperature_script=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../temperature.py")
root=$(realpath "$1")
n=${2:-3520}
cd "$root/run"
mkdir -p "$root/log"
source scripts/device_lock.sh
device_lock
verify_build() {
    sha256sum --check --status ../src.sha256
    sha256sum --check --status ../binaries.sha256
}
verify_build
check_timing() {
    PYTHONPATH=scripts python3 -B - "$1" "$2" <<'PYTHON'
import re, sys
from lib.oz_logs import timing_reasons
raw = open(sys.argv[1]).read()
if not (re.search('^VERIFY,.*?,pass$', raw, re.M) and
        re.search('^WHOLE-CHECK,identical=1,filled=1,sentinel=1,post_timing=1,counts=1', raw, re.M)
        and 'ref=Dot2' in raw and 'whole_ms=' in raw and 'TELEM,stage=whole,' in raw):
    sys.exit('incomplete validation')
issues = timing_reasons(raw, legacy=False, stages=sys.argv[2].split(','))
print("timing", issues or "PASS", "all stages:", timing_reasons(raw, legacy=False) or "PASS")
sys.exit(int(bool(issues)))
PYTHON
}

measure() {
    local name=$1 cmd=$2 stages=${3:-whole} j file temp_mC stem="$root/log/$1"
    if [[ -e $stem.ok ]]; then
        file=$(<"$stem.ok")
        if [[ $file != "$name-"[123].log || ! -f $root/log/$file ]] ||
           [[ $(head -1 "$root/log/$file") != "$cmd" ]]; then
            echo "Invalid or stale measurement marker: $stem.ok" >&2
            return 2
        fi
        check_timing "$root/log/$file" "$stages"
        return $?
    fi
    for j in 1 2 3; do
        file="$stem-$j.log"
        [[ ! -e $file ]] || continue
        temp_mC=$(python3 -B "$temperature_script") || return 2
        echo "$(date -Iseconds) $name $j"
        printf '%s\nstart=%s temp_mC=%s\n' "$cmd" "$(date -Iseconds)" "$temp_mC" > "$file" || return 2
        if ! ./scripts/run.sh "$cmd" >> "$file" 2>&1; then
            tail -8 "$file" | cut -c1-220
            return 1
        fi
        grep -E '^(RESULT|VERIFY|WHOLE-PIPELINE),' "$file" || return 1
        if check_timing "$file" "$stages"; then
            basename "$file" > "$stem.ok" || return 2
            return 0
        fi
    done
    echo "No valid timing for $name" >&2
    return 1
}

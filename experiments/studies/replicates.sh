#!/usr/bin/env bash
# The first two repetitions omit the Dot2 reference. The final one includes it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/workloads/device.sh" "${1:?Usage: replicates.sh SNAPSHOT}"
for i in 1 2 3; do
    cmd="env OZ_TIME_WHOLE=1 OZ_TIMING=steady"
    if [[ $i != 3 ]]; then cmd+=" OZ_NOVERIFY=1"; fi
    cmd+=" ./src/build/ozaki2_bfp8 14080 14080 14080 24 1 3"
    dest="../log/repeat-$i.log"
    if [[ ! -e $dest ]]; then
        tmp=$(mktemp "../log/repeat-$i.XXXXXXXX")
        python3 -B "$temperature_script" >/dev/null
        echo "$cmd" > "$tmp"
        ./scripts/run.sh "$cmd" >> "$tmp" 2>&1
        check_repeat="$tmp"
    else
        check_repeat="$dest"
        [[ $(head -1 "$dest") == "$cmd" ]] || { echo "Wrong command in $dest" >&2; exit 1; }
    fi
    PYTHONPATH="scripts:$here" python3 -B - "$i" "$check_repeat" <<'PY'
import sys
from pathlib import Path
from collect import extract
extract(Path(sys.argv[2]), "repeat", "II", "bfp8", 14080, sys.argv[1] == "3")
PY
    if [[ $check_repeat != "$dest" ]]; then mv "$check_repeat" "$dest"; fi
done
verify_build

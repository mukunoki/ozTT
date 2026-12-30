#!/usr/bin/env bash
# Exercise both decomposition methods and validate the outputs with Dot2.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --check --quiet results/src.sha256 generated/binaries.sha256
mkdir -p generated
dir=$(mktemp -d generated/smoke.XXXXXXXX)
echo "Logs in $dir"
for scheme in 1 2; do
    if [[ $scheme == 1 ]]; then opts='10 9'; name=ozaki_full
    else opts=24; name=ozaki2_full; fi
    log="$dir/ozaki$scheme.log"
    ./scripts/run.sh "./src/build/ozaki${scheme}_bfp8 3520 3520 3520 $opts 1 1" >"$log" 2>&1 || {
        tail -12 "$log" >&2
        exit 1
    }
    grep -qF '[ref=Dot2]' "$log"
    grep -Fx "VERIFY,$name,pass" "$log"
done

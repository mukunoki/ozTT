#!/usr/bin/env bash
# Hold the same lock as scripts/run.sh from temperature sampling until exit.
set -euo pipefail
source scripts/device_lock.sh
device_lock
sensor=$(dirname "$0")/temperature.py
mode=$1
cmd=$2
case "$mode" in
    cold) ;;
    steady) python3 -B "$sensor" >/dev/null ;;
    retune-cold|retune-steady) python3 -B "$sensor" "$mode" ;;
    joint)
        temp=$(python3 -B "$sensor")
        printf '%s\nstart_mC=%s\n' "$cmd" "$temp"
        exec bash scripts/run.sh "$cmd" ;;
    *) echo "Unknown device run mode: $mode" >&2; exit 2 ;;
esac
printf '%s\n' "$cmd"
exec bash scripts/run.sh "$cmd"

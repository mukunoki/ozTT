#!/usr/bin/env bash
# Backward-compatible entry point for the scaled Horner experiments.
set -euo pipefail
d=$1
shift
exec python3 -B "$(dirname "$0")/measure.py" "$d" scaled "$@"

#!/usr/bin/env bash
# Build the ordinary standalone drivers by default. --cached is for device.py only.
set -euo pipefail
d=$1
shift
p=studies/practical
mkdir -p "$d"
sha256sum --check --status results/src.sha256 generated/binaries.sha256
for mode in wide1 raised norm base1 base2; do
    bash "$p/drivers.sh" "$d" "$mode" "$@"
done
sha256sum --check --status results/src.sha256 generated/binaries.sha256

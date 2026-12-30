#!/usr/bin/env bash
# Create a new measurement workspace. Print the absolute path for the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --check --quiet results/src.sha256 generated/binaries.sha256
d=$(mktemp -d "$PWD/generated/snapshot.XXXXXXXX")
mkdir -p "$d/run/generated"
cp results/src.sha256 generated/binaries.sha256 "$d/"
cp generated/{image.id,binaries.sha256} "$d/run/generated/"
cp -a scripts tools "$d/run/"
tar --exclude=src/generated --exclude=src/.cache -cf - src | tar -xf - -C "$d/run"
(cd "$d/run" && sha256sum --check --quiet ../src.sha256 ../binaries.sha256)
printf '%s\n' "$d"

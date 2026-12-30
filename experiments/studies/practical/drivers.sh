#!/usr/bin/env bash
set -euo pipefail
. scripts/provenance.sh
podman run --rm -v "$PWD:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" -w /home/user/tt \
    "$PROV_IMAGE" python3 -B studies/practical/drivers.py "$@"

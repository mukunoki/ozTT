#!/usr/bin/env bash
# The argument is one shell command interpreted inside the container.
set -euo pipefail
[[ $# == 1 && -n $1 ]] || { echo 'Usage: scripts/run.sh "COMMAND"' >&2; exit 2; }
cd "$(dirname "$0")/.."
source scripts/provenance.sh
source scripts/device_lock.sh
dev=$PROV_DEVICE
huge=${TT_HUGEPAGES:-/dev/hugepages-1G}
cache=${TT_HOME_MOUNT:-"${XDG_CACHE_HOME:-$HOME/.cache}/ttgemm/home"}
[[ -c $dev && -d $huge && -d $PROV_METAL_SRC/build_Release/lib ]] || {
    echo "Check TT_DEVICE, TT_HUGEPAGES and TT_METAL_SRC (see docs/installation.md)." >&2
    exit 2
}
mkdir -p "$cache"
device_lock
image=$(podman image inspect "$PROV_IMAGE" --format '{{.Id}}')
if [[ -e generated/image.id && $(<generated/image.id) != "$image" ]]; then
    echo "Image changed since the build. Rebuild before running." >&2
    exit 2
fi
id=${dev##*/}
[[ $id =~ ^[0-9]+$ ]] || id=''
podman run --rm --network=none --device="$dev" \
    -e "OZ_TELEM_DEV=$id" -e "OZ_IMAGE_ID=$image" \
    -v "$huge:/dev/hugepages-1G" -v "$cache:/home/user" \
    -v "$PWD:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -e TT_METAL_SRC=/tt-metal -e TT_METAL_RUNTIME_ROOT=/tt-metal -e TT_METAL_HOME=/tt-metal \
    -e ARCH_NAME=blackhole -e HOME=/home/user -w /home/user/tt \
    "$image" bash --noprofile --norc -c "$1" 9>&-

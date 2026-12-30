#!/usr/bin/env bash
# Build in a fixed container path. Runtime JIT uses this path to locate the kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/provenance.sh
[[ -d "$PROV_METAL_SRC/build_Release/lib" ]] || {
    echo "Set TT_METAL_SRC to a built tt-metal tree (see docs/installation.md)." >&2
    exit 2
}
sha256sum --quiet -c results/src.sha256
mkdir -p generated
image=$(podman image inspect "$PROV_IMAGE" --format '{{.Id}}')
podman run --rm --network=none -v "$PWD:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" \
  -e TT_METAL_HOME=/tt-metal -e ARCH_NAME=blackhole -w /home/user/tt/src \
  "$image" make -B -j"${JOBS:-4}" all
sha256sum --quiet -c results/src.sha256
sha256sum src/build/ozaki{1,2}_{bf16,bfp2,bfp4,bfp8,fp16,fp32,fp8,int8} > generated/binaries.sha256
printf '%s\n' "$image" > generated/image.id
echo "Built 16 drivers plus the baselines, hardware probes and host tools."

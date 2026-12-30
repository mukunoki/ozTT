#!/usr/bin/env bash
# Run from the repository root with a fresh directory under generated/.
set -euo pipefail
here=$(dirname "$0")
out=$(realpath -e "${1:?Pass an empty directory under generated/}")
[[ "$out" == "$PWD"/generated/* && -d "$out" && -z "$(ls -A "$out")" ]]
out=${out#"$PWD"/}
sha256sum --quiet -c results/src.sha256 generated/binaries.sha256
. scripts/provenance.sh
bash studies/practical/drivers.sh "$out" norm
for variant in std ext; do
    base=src
    if [[ $variant == ext ]]; then base="$out/norm"; fi
    mkdir "$out/$variant"
    cp -R "$base/common" "$base/ozaki2" "$out/$variant/"
    patch --batch --forward --fuzz=0 -d "$out/$variant" -p1 < "$here/joint.patch"
    podman run -i --rm -v "$PWD:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" \
        -w /home/user/tt "$PROV_IMAGE" python3 -B - "$out/$variant" <<'PY'
import shlex
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
cmd = shlex.split(Path("src/build/ozaki2_bfp8.cmd").read_text().splitlines()[1])
cmd = [f'-DOZ_SRC_DIR="{root}/"' if s.startswith("-DOZ_SRC_DIR=")
       else s.replace("build/ozaki2_bfp8", str(root) + "_bfp8") for s in cmd]
subprocess.run(cmd, cwd=root, check=True)
PY
done

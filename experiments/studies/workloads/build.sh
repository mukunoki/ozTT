#!/usr/bin/env bash
# Build the two additional drivers in the same tt-metal image, without a device.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
shift
cd "$root"
. scripts/provenance.sh
sha256sum --check --status ../src.sha256
python3 "$here/prepare.py" . "$@"
podman run --rm -v "$root:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -w /home/user/tt/src "$PROV_IMAGE" bash -ec '
    for i in 1 2; do
        # Use the main binary compilation flags, with new dependencies and output.
        python3 - "$i" <<PY
import shlex,subprocess,sys
i=sys.argv[1]
name="build/ozaki"+i+"_bfp8"
cmd=shlex.split(open(name+".cmd").read().splitlines()[1])
idx=cmd.index("ozaki"+i+"/ozaki"+i+"_main.cpp")
cmd[idx]="../driver"+i+".cpp"
cmd=[s.replace(name,"../study"+i) for s in cmd]
print(shlex.join(cmd),flush=True)
subprocess.run(cmd,check=True)
PY
    done'
sha256sum study{1,2} driver{1,2}.cpp inputs.hpp bike.txt > ../study.sha256

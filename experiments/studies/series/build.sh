#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1/run"
. scripts/provenance.sh
sha256sum -c --status ../src.sha256
python3 -B "$here/prepare.py"
cp "$here/series.cpp" .
mount=(-v "$PWD:/home/user/tt")
podman run --rm "${mount[@]}" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -w /home/user/tt/src "$PROV_IMAGE" python3 -c '
import shlex, subprocess
name="build/ozaki2_bfp8"
cmd=shlex.split(open(name+".cmd").read().splitlines()[1])
cmd[cmd.index("ozaki2/ozaki2_main.cpp")]="../series.cpp"
cmd=[s.replace(name,"../series2") for s in cmd]
print(shlex.join(cmd),flush=True)
subprocess.run(cmd,check=True)'
podman run --rm "${mount[@]}" -w /home/user/tt localhost/ttgemm-dgemmref:latest \
    g++-12 -DSERIES_CPU -std=gnu++20 -fopenmp -O3 -march=native -ffp-contract=off -Isrc \
    series.cpp -lopenblas -lquadmath -o series_cpu
sha256sum series2 series_cpu series.cpp series_driver.hpp series_whole.hpp power.txt > ../series.sha256

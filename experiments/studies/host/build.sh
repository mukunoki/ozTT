#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1/run"
. scripts/provenance.sh
sha256sum -c --status ../src.sha256
python3 -B "$here/prepare.py"
cp "$here/host.hpp" .
mount=(-v "$PWD:/home/user/tt")
podman run --rm "${mount[@]}" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -w /home/user/tt/src "$PROV_IMAGE" python3 -c '
import shlex, subprocess
jobs=[]
for i in (1,2):
    name=f"build/ozaki{i}_bfp8"
    cmd=shlex.split(open(name+".cmd").read().splitlines()[1])
    cmd[cmd.index(f"ozaki{i}/ozaki{i}_main.cpp")]=f"../host{i}.cpp"
    cmd=[s.replace(name,f"../host{i}") for s in cmd]
    print(shlex.join(cmd),flush=True)
    jobs.append(subprocess.Popen(cmd))
if any([job.wait() for job in jobs]): raise SystemExit(1)'
podman run --rm "${mount[@]}" -v "$here:/code:ro" -w /home/user/tt localhost/ttgemm-dgemmref:latest \
    g++-12 -std=gnu++20 -fopenmp -O3 -march=native -ffp-contract=off -I. -Isrc \
    /code/cpu.cpp -lopenblas -lquadmath -o host_cpu
sha256sum host{1,2} host{1,2}.cpp host.hpp host{1,2}_whole.hpp host_cpu > ../host.sha256

#!/usr/bin/env bash
# Compile only two host-side accuracy drivers outside the immutable source tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1/run"
. scripts/provenance.sh
sha256sum --check --status ../src.sha256
sha256sum --check --status ../binaries.sha256
python3 -B "$here/prepare.py" . "${2:-}"
podman run --rm -v "$PWD:/home/user/tt" -w /home/user/tt \
    "$PROV_IMAGE" bash -ec '
    c++ -std=gnu++20 -O2 -fopenmp -ffp-contract=off -Isrc -x c++ - -o test-inputs -lquadmath <<CPP
#include "samples.hpp"
int main() {
    std::vector<double> a,b,c,d;
    paper_operands(a,b,64,64,64,7);
    paper_operands(c,d,64,64,64,8);
    return (a == c || b == d) ? 1 : 0;
}
CPP
    ./test-inputs
    OZ_PHI=1 ./test-inputs
    PAPER_CASE=cancel ./test-inputs
    PAPER_CASE=bike ./test-inputs'
podman run --rm -v "$PWD:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -w /home/user/tt/src "$PROV_IMAGE" python3 -c '
import shlex, subprocess
for i in (1, 2):
    name = f"build/ozaki{i}_bfp8"
    cmd = shlex.split(open(name+".cmd").read().splitlines()[1])
    cmd[cmd.index(f"ozaki{i}/ozaki{i}_main.cpp")] = f"../sample{i}.cpp"
    cmd = [s.replace(name,f"../sample{i}") for s in cmd]
    print(shlex.join(cmd),flush=True)
    subprocess.run(cmd, check=True)'
sha256sum sample{1,2} sample{1,2}.cpp samples.hpp bike{0,1}.txt > ../sample.sha256

#!/usr/bin/env bash
# Check both the planner and first-pass arithmetic for every measured two-pass set.
set -euo pipefail
d=$1
p=studies/practical
t=$p/wide/retune
for mode in raised norm; do
    bash "$d/host.sh" g++-12 -std=gnu++20 -O2 -ffp-contract=off -I"/trial/$mode" \
        -Isrc -Itools -I. "$p/wide/check_grid.cpp" -o "/trial/grid-$mode" -lquadmath
done
bash "$d/host.sh" g++-12 -std=gnu++20 -O3 -ffp-contract=off -I/trial/raised \
    -Isrc -Itools -I. "$t/plans.cpp" -lquadmath -o /trial/plans
PYTHONPATH="$t" python3 -B - "$@" <<'PY'
import argparse
import re
import subprocess
from device import GROUPS, arguments, label, verify_log

args = arguments(argparse.ArgumentParser())
d = args.directory
seen = set()
for index in args.groups:
    n, phi, seed, plans = GROUPS[index]
    if phi != 8:
        continue
    widths = sorted({str(b) for mode,b in plans if mode in ("raised", "norm")})
    out = subprocess.check_output(["bash", d/"host.sh", "env", "OZ_PHI=8", "/trial/plans",
                                   str(n), str(seed), *widths], text=True)
    actual = {b: mods for b, *mods in (line.split() for line in out.splitlines())}
    for mode, width in plans:
        if mode not in ("raised", "norm"):
            continue
        path = d / (label(n, phi, seed, mode, width) + ".log")
        text = verify_log(path, n, phi, seed, mode, width)
        mods = re.findall(r"\d+", re.search(r" m=\{(.*?)\}", text)[1])
        assert actual[str(width)] == mods, path
        key = (mode, width, *mods)
        if key in seen:
            continue
        seen.add(key)
        print(path.name, flush=True)
        subprocess.run(["bash", d/"host.sh", "/trial/grid-"+mode, str(width), *mods], check=True)
print("Verified", len(seen), "first-pass configurations")
PY

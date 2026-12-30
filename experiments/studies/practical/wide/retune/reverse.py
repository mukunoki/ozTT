"""Repeat the uniform controls in reverse order, using the same binaries and inputs."""
import os
from pathlib import Path
import shutil
import sys

from device import N, UNIFORM, measure
from watch import run
from evidence import check_build

check_build()
d = Path(sys.argv[1])
out = d / "reverse"
out.mkdir(exist_ok=True)
for name in ["host.sh", "check_retune", *(m+"_bfp8" for m,_ in UNIFORM)]:
    shutil.copy2(d / name, out / name)
ref = f"{N}-0-7.ref"
if not (out / ref).exists():
    os.link(d / ref, out / ref)
for mode, width in reversed(UNIFORM):
    measure(out, N, 0, 7, mode, width)
run(out, N, 0, 7, UNIFORM[::-1])
check_build()

"""Optional: compare the TRISC math code when a fresh build printed its JIT paths."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys

d = Path(sys.argv[1])
for before, after, width, kernels in [
    ("base1", "wide1", 10, ("slice_tf_num", "recon_tf_i32in")),
    ("base2", "raised", 54, ("modslice_digit", "recon_crt")),
]:
    for kernel in kernels:
        digests = []
        for mode in (before, after):
            text = (d / f"14080-0-7-{mode}-{width}.log").read_text()
            regex = r"^cd /home/user/(\.cache/tt-metal-cache/\d+/kernels/" + kernel + r"/\d+/trisc1/)"
            paths = set(re.findall(regex, text, re.M))
            if len(paths) != 1:
                raise ValueError(f"need JIT compilation paths for {mode} {kernel}, found {len(paths)}")
            elf = Path.home() / paths.pop() / "trisc1.elf.xip.elf"
            data = subprocess.check_output(["readelf", "-x", ".text", elf])
            if not data.strip():
                raise ValueError("missing .text")
            digests.append(hashlib.sha256(data).hexdigest())
        print(before, after, width, kernel, *digests)
        assert digests[0] == digests[1]

"""Check each complete group with one host invocation and one shared denominator."""

import argparse
import subprocess
import time

from device import GROUPS, arguments, label, verify_log
from evidence import record


def wait_for(path, timeout):
    deadline = time.monotonic() + timeout
    while not (path.is_file() and path.read_text().endswith("COMPLETE\n")):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"missing or incomplete run: {path}")
        time.sleep(2)


def run(d, n, phi, seed, plans, timeout=0):
    names = [label(n, phi, seed, m, w) for m, w in plans]
    inputs = []
    for name, (mode, width) in zip(names, plans):
        path = d / (name + ".log")
        wait_for(path, timeout)
        text = verify_log(path, n, phi, seed, mode, width)
        if (d / (name + ".c")).stat().st_size != 8 * n * n:
            raise ValueError(f"wrong output size for {name}")
        inputs.append((record(text, "DOT2,"), record(text, "CHECKSUM,")["chash"]))

    env = [f"OZ_PHI={phi}"] if phi else []
    paths = [f"/trial/{name}.c" for name in names]
    cmd = [
        "bash",
        d / "host.sh",
        "env",
        *env,
        "taskset",
        "-c",
        "0-7",
        "/trial/check_retune",
        str(n),
        str(seed),
        f"/trial/{n}-{phi}-{seed}.ref",
        *paths,
    ]
    lines = subprocess.check_output(cmd, text=True).splitlines(keepends=True)
    if len(lines) != 3 + 2 * len(names):
        raise ValueError(f"unexpected checker output for {n}-{phi}-{seed}")
    base = "".join(lines[:3])
    ref = record(base, "DOT2,")
    operands = record(base, "OPERANDS,")
    record(base, "ERR,device=OpenBLAS,")
    if (operands["n"], operands["seed"]) != (str(n), str(seed)):
        raise ValueError("wrong reference input")
    for k, name in enumerate(names):
        header, result = lines[3 + 2 * k : 5 + 2 * k]
        chash = record(result, "ERR,device=p150a,")["chash"]
        if header.strip() != "OUTPUT," + paths[k] or (ref, chash) != inputs[k]:
            raise ValueError(f"reference or output hash mismatch for {name}")
        print(name, result.strip(), flush=True)
        (d / (name + ".checked")).write_text(base + result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait per unfinished run")
    args = arguments(parser)
    for index in args.groups:
        run(args.directory, *GROUPS[index], timeout=args.wait)

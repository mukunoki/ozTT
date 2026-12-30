"""Device runs only. Keep FP64 output matrices until every run in a group is checked."""

import argparse
import os
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evidence import check_build, check_config, record

RUNNER = Path(__file__).resolve().parents[3] / "run_device.sh"
N = 14080
TIME = [
    ("wide1", 20),
    ("wide1", 21),
    ("wide1", 19),
    ("raised", 112),
    ("norm", 120),
    ("raised", 120),
    ("norm", 112),
]
UNIFORM = [("base1", 10), ("wide1", 10), ("base2", 54), ("raised", 54)]
HOLD = sorted(TIME, key=lambda item: (item[0] == "norm", item[1]))
SMALL = [("wide1", 19), ("raised", 112)]
GROUPS = [
    (N, 8, 7, TIME),
    (N, 0, 7, UNIFORM),
    *((N, 8, s, HOLD) for s in range(30, 35)),
    *((3520, 8, s, SMALL) for s in (7, 23, 24, 25, 26, 27, 28, 29)),
]


def label(n, phi, seed, mode, width):
    return f"{n}-{phi}-{seed}-{mode}-{width}"


def verify_log(log, n, phi, seed, mode, width, *, complete=True):
    text = log.read_text()
    if complete and not text.endswith("COMPLETE\n"):
        raise RuntimeError(f"incomplete log {log}")
    scheme = "I" if mode in ("wide1", "base1") else "II"
    # The two CRT implementations can have the same b, moduli and pass
    # count. CONFIG alone cannot distinguish swapped runs.
    cmd = shlex.split(text.splitlines()[1])
    drivers = [i for i, arg in enumerate(cmd) if Path(arg).name == mode + "_bfp8"]
    if len(drivers) != 1:
        raise ValueError(f"expected driver {mode}_bfp8 in {log}")
    (pos,) = drivers
    if cmd[pos + 1 : pos + 4] != [str(n)] * 3 or f"PRACTICAL_SEED={seed}" not in cmd[:pos]:
        raise ValueError(f"wrong input for {log}")
    cfg = check_config(
        text,
        seed=seed,
        phi=phi,
        scheme=scheme,
        width=width,
        timing=seed == 7 and n == N,
        passes=2 if phi else 0,
    )
    if cfg["chash"] != record(text, "CHECKSUM,")["chash"]:
        raise ValueError(f"mismatched output hashes in {log}")
    return text


def measure(d, n, phi, seed, mode, width):
    prefix = label(n, phi, seed, mode, width)
    log = d / (prefix + ".log")
    dst = d / (prefix + ".c")
    if log.exists() or dst.exists():
        if log.is_file() and dst.is_file() and dst.stat().st_size == 8 * n * n:
            verify_log(log, n, phi, seed, mode, width)
            return
        raise RuntimeError(f"partial run {log}")
    timed = seed == 7 and n == N
    ref = d / f"{n}-{phi}-{seed}.ref"
    exe = d / (mode + "_bfp8")
    if not ref.is_file() or not exe.is_file():
        raise RuntimeError(f"missing {ref} or {exe}")
    tmp = d / "output.bin"
    opts = ["OZ_MIN_BITS=1", f"PRACTICAL_SEED={seed}", f"RETUNE_REF={ref}", f"OZ_DUMP_C={tmp}"]
    if phi:
        opts.append(f"OZ_PHI={phi}")
    if mode in ("wide1", "base1"):
        args = [width, width - 1]
    else:
        args = [24]
        opts += [f"OZ2_B={width}"]
        if phi:
            opts += ["OZ2_FP64=1", "OZ2_PASSES=2"]
    if timed:
        opts += ["OZ_TIMING=steady", "OZ_TIME_WHOLE=1"]
    cmd = shlex.join(["env", *opts, str(exe), *map(str, [n, n, n, *args, 1, 3 if timed else 1])])
    print(time.ctime(), prefix, flush=True)
    with log.open("x") as f:
        run_mode = "retune-steady" if timed else "retune-cold"
        subprocess.run(["bash", RUNNER, run_mode, cmd], stdout=f, stderr=subprocess.STDOUT, check=True)
    verify_log(log, n, phi, seed, mode, width, complete=False)
    save_output(log, tmp, dst, n)


def save_output(log, tmp, dst, n):
    text = log.read_text()
    if "Test Passed" not in text:
        raise RuntimeError("no successful run in log")
    header = struct.pack("<8s4I", b"OZDUMP1\0", n, n, n, 0)
    if record(text, "DUMP,").get("path") != str(tmp) or tmp.stat().st_size != len(header) + 8 * (
        3 * n * n + 2 * n
    ):
        raise RuntimeError(f"missing or truncated dump for {log}")
    # Store only C. The same checked pair of Dot2 matrices is used for all cases.
    with tmp.open("rb", buffering=0) as src:
        if src.read(len(header)) != header:
            raise RuntimeError(f"bad dump header for {log}")
        # copy_file_range uses the kernel offset, so keep the stream unbuffered.
        with dst.open("xb", buffering=0) as out:
            left = n * n * 8
            while left:
                size = os.copy_file_range(src.fileno(), out.fileno(), left)
                if not size:
                    raise RuntimeError("short dump")
                left -= size
    with log.open("a") as f:
        print("COMPLETE", file=f)
    print(
        time.ctime(),
        *(x[:200] for x in text.splitlines() if x.startswith(("CHECKSUM,", "TELEM,stage=whole,"))),
        flush=True,
    )


def prepare_reference(d, n, phi, seed):
    dst = d / f"{n}-{phi}-{seed}.ref"
    if dst.exists():
        if dst.stat().st_size != 40 + 16 * n * n:
            raise RuntimeError(f"truncated reference {dst}")
        return
    part = dst.with_suffix(".ref.part")
    env = [f"OZ_PHI={phi}"] if phi else []
    subprocess.run(
        [
            "bash",
            d / "host.sh",
            "env",
            *env,
            "taskset",
            "-c",
            "0-7",
            "/trial/makeref",
            str(n),
            str(seed),
            f"/trial/{part.name}",
        ],
        check=True,
    )
    part.replace(dst)


def arguments(parser):
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--groups", type=int, nargs="+", choices=range(len(GROUPS)), default=range(len(GROUPS))
    )
    args = parser.parse_args()
    if args.directory.is_absolute() or not args.directory.resolve().is_relative_to(
        Path("generated").resolve()
    ):
        parser.error("use a relative directory under generated/")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", action="store_true")
    args = arguments(parser)
    check_build()
    for index in args.groups:
        n, phi, seed, plans = GROUPS[index]
        if args.references:
            prepare_reference(args.directory, n, phi, seed)
        else:
            for mode, width in plans:
                measure(args.directory, n, phi, seed, mode, width)
    check_build()


if __name__ == "__main__":
    main()

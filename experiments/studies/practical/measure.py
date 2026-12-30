"""Collect full-output accuracy and optional steady timings on p150a."""

import argparse
import shlex
import subprocess
import time
from pathlib import Path

if __package__:
    from .evidence import check_build, check_config, record
else:
    from evidence import check_build, check_config, record

HERE = Path(__file__).resolve().parent
ROUTES = {
    x[0]: x
    for x in (line.split("\t") for line in (HERE.parents[1] / "scripts/routes.tsv").read_text().splitlines())
    if x[0].startswith(("I-", "II-"))
}
FORMATS = ("bfp8", "bf16", "fp16", "fp32", "int8", "fp8", "bfp4", "bfp2")


def candidates():
    for fmt in FORMATS:
        p = int(ROUTES["I-" + fmt][9])
        for width in (p - 1, p):
            yield fmt, "I", width
        if fmt in ("bfp2", "bfp4"):
            for width in range(p - 2, p - 5 if fmt == "bfp2" else p - 3, -1):
                yield fmt, "I", width
        for width in (50, 51, 52, 53, 54):
            yield fmt, "II", width


def measure(
    d, fmt, scheme, width, seed=7, phi=0, n=3520, passes=0, timing=False, *, driver=None, scaled=False
):
    route = ROUTES[scheme + "-" + fmt]
    exe = driver or (Path("src/build") / route[6] if seed == 7 else d / route[6])
    mode = "steady" if timing else "cold"
    name = f"{n}-{seed}-{phi}-{fmt}-{scheme}-{width}-{passes}-{'scaled' if scaled else mode}"
    log = d / (name + ".log")
    dump = d / ("wide.bin" if scaled else "output.bin")

    def verify():
        text = log.read_text()
        cfg = check_config(
            text, seed=seed, phi=phi, scheme=scheme, width=width, timing=timing, fmt=fmt, passes=passes
        )
        if cfg["chash"] != record(text, "CHECKSUM,")["chash"]:
            raise ValueError(f"output hash mismatch in {log}")
        info = record(text, "DUMP,")
        if info.get("path") != str(dump) or any(info.get(k) != str(n) for k in ("M", "N", "K")):
            raise ValueError(f"wrong dump in {log}")

    if log.exists():
        if log.read_text().endswith("COMPLETE\n"):
            verify()
            return
        raise RuntimeError(f"partial log {log}")
    env = ["OZ_MIN_BITS=1", f"OZ_DUMP_C={dump}"]
    hostenv = []
    if seed != 7 or driver is not None:
        env.append(f"PRACTICAL_SEED={seed}")
    if phi:
        hostenv.append(f"OZ_PHI={phi}")
        env.extend(hostenv)
    if timing:
        env.extend(["OZ_TIMING=steady", "OZ_TIME_WHOLE=1"])
    if scheme == "I":
        args = [width, width - 1]
    else:
        env.append(f"OZ2_B={width}")
        if passes:
            env.extend(["OZ2_FP64=1", f"OZ2_PASSES={passes}"])
        args = [route[11]]
    cmd = shlex.join(["env", *env, str(exe), *map(str, [n, n, n, *args, 1, 3 if timing else 1])])
    print(time.strftime("%H:%M:%S"), name, flush=True)
    with log.open("x") as out:
        subprocess.run(
            ["bash", HERE.parent / "run_device.sh", mode, cmd],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
        verify()
        subprocess.run(
            [
                "bash",
                str(d / "host.sh"),
                "env",
                *hostenv,
                "taskset",
                "-c",
                "0-7",
                "/trial/check",
                "/trial/" + dump.name,
                str(seed),
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
        print("COMPLETE", file=out)


def scaled_case(value):
    try:
        seed, phi, width = map(int, value.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected SEED-PHI-P") from None
    if not (1 <= seed <= 1000000 and phi >= 0 and 1 <= width <= 21):
        raise argparse.ArgumentTypeError("invalid SEED-PHI-P")
    return seed, phi, width


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="relative to repository root")
    parser.add_argument("mode", choices=["tune", "test", "wide", "time", "scaled"])
    parser.add_argument("cases", nargs="*", type=scaled_case, metavar="SEED-PHI-P")
    opt = parser.parse_args()
    if bool(opt.cases) != (opt.mode == "scaled"):
        parser.error("supply SEED-PHI-P cases only for scaled mode")
    d = opt.directory
    if d.is_absolute() or ".." in d.parts:
        raise ValueError("use a directory under the project")
    check_build()
    if opt.mode == "scaled":
        for seed, phi, width in opt.cases:
            measure(d, "bfp8", "I", width, seed, phi, driver=d / "extended_bfp8", scaled=True)
    elif opt.mode == "tune":
        for f, s, w in candidates():
            measure(d, f, s, w)
    elif opt.mode == "test":
        for line in (d / "plans.txt").read_text().splitlines():
            f, s, w = line.split()
            measure(d, f, s, int(w), seed=23)
    elif opt.mode == "wide":
        for phi, p, b in [(4, 12, 63), (8, 13, 72)]:
            measure(d, "bfp8", "I", p, 7, phi)
            measure(d, "bfp8", "II", b, 7, phi, passes=1 if phi == 4 else 2)
        for seed in [7, 23, 24]:
            for phi, p, b in [(2, 11, 59), (4, 14, 73), (8, 17, 100)]:
                measure(d, "bfp8", "I", p, seed, phi)
                measure(d, "bfp8", "II", b, seed, phi, passes=2 if phi >= 4 else 1)
    else:
        for f, s, w in [("bfp8", "I", 9), ("bfp8", "II", 52)]:
            measure(d, f, s, w, n=14080, timing=True)
        for s, w in [("I", 10), ("II", 54)]:
            measure(d, "bfp8", s, w, n=14080)
    check_build()

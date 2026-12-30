"""Run the three uniform v2 cases or verify their small, portable result files."""
import argparse
import csv
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
SIZES = (3520, 7040, 14080)
EXPECTED = {
    "native": [("cuBLAS", "")],
    "adp": [("cuBLAS", "")],
    "gemmul8": [("INT8", str(i)) for i in (13, 14, 15)] + [("FP8", str(i)) for i in (9, 10, 11)],
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def records(raw, key):
    return [dict(field.split("=", 1) for field in line.split(",")[1:])
            for line in raw.splitlines() if line.startswith(key + ",")]


def operands(raw, n):
    op, = records(raw, "OPERANDS")
    with (HERE.parent / "workloads/results.csv").open() as f:
        ref, = [r for r in csv.DictReader(f) if r["case"] == "uniform" and int(r["n"]) == n
                and r["scheme"] == "OpenBLAS"]
    require(op == dict(case="random", n=str(n), ahash=ref["ahash"], bhash=ref["bhash"]),
            f"wrong inputs at n={n}: {op}")
    return op


def parse(raw, n, mode):
    op = operands(raw, n)
    dev, = records(raw, "DEVICE")
    require(dev.pop("policy") == {"adp": "adp-requested"}.get(mode, mode), "math policy")
    require(re.fullmatch("[0-9a-f]{64}", dev["gpu_digest"]), "device identifier")
    for key in ("name", "cc", "driver", "runtime", "cublas"):
        require(dev[key], key)
    require(raw.count("Reference: Dot2") == 1 and "failed:" not in raw, "missing Dot2 or failed run")
    emu = records(raw, "EMULATION")
    if mode == "adp":
        e, = emu
        require(e["strategy"] == "eager" and e["control"] == "dynamic" and e["offset"] == "0"
                and int(e["maxbits"]) > 0, "ADP controls")
    else:
        require(not emu, "unexpected ADP")
    results = records(raw, "BASELINE")
    require([(r["backend"], r.get("moduli", "")) for r in results] == EXPECTED[mode], "method/count")
    rows = []
    for r in results:
        if mode == "gemmul8":
            require(r["fastmode"] == r["reuse"] == "0" and int(r["workspace"]) > 0, "GEMMul8 mode")
        ms, err, warm = (float(r[k]) for k in ("ms", "rel_fro", "warm_s"))
        require(all(map(math.isfinite, (ms, err, warm))) and ms > 0 and err > 0, "invalid measurement")
        require(int(r["n"]) == n and warm >= 10 and r["iters"] == "3", "timing conditions")
        require(re.fullmatch("[0-9a-f]{16}", r["chash"]), "output hash")
        require(abs(-math.log2(err) - float(r["bits"])) <= 0.00501, "bits vs relative error")
        method = {"native": "cuBLAS-FP64", "adp": "cuBLAS-ADP-requested",
                  "gemmul8": "GEMMul8-" + r["backend"]}[mode]
        rows.append(dict(n=n, method=method, num_moduli=r.get("moduli", ""), ms=r["ms"],
                         TFLOPS=f"{2*n**3/(1e9*ms):.6f}", rel_fro=r["rel_fro"], bits=r["bits"],
                         reached53=int(err <= 2**-53), ahash=op["ahash"], bhash=op["bhash"],
                         chash=r["chash"], warm_s=r["warm_s"], iters=r["iters"],
                         raw_sha256=sha256(raw.encode()).hexdigest()))
    return dev, rows


def run(folder, check_only):
    exe = folder / "measure"
    build = (folder / "build.txt").read_text()
    mode = build.splitlines()[0]
    require(mode in EXPECTED and sha256(exe.read_bytes()).hexdigest() + "  measure" in build, "build")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OZ_", "OZ2_", "CUBLAS_", "PAPER_"))}
    require(not env.get("LD_PRELOAD"), "use a clean environment without BLAS interposition")
    env.setdefault("OMP_NUM_THREADS", "8")
    if mode != "adp":
        env["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "0"
    for n in SIZES:
        raw = subprocess.check_output([exe, str(n)], text=True, env=dict(env, PAPER_CHECK_INPUTS="1"))
        print(mode, "input OK", operands(raw, n), flush=True)
    if check_only:
        return
    dest = folder / "results"
    dest.mkdir()
    (dest / "build.txt").write_text(build + "OMP_NUM_THREADS=" + env["OMP_NUM_THREADS"] + "\n")
    for n in SIZES:
        print(mode, n, "measuring and verifying with Dot2", flush=True)
        raw = subprocess.check_output([exe, str(n)], text=True, env=env)
        # Check that all methods used the same device without publishing its UUID.
        raw = re.sub(r",uuid=([0-9a-f]{32})$", lambda m: ",gpu_digest=" + sha256(m[1].encode()).hexdigest(),
                     raw, flags=re.M)
        (dest / f"{n}.txt").write_text(raw)
        _, rows = parse(raw, n, mode)
        for r in rows:
            print(n, r["method"], r["num_moduli"], r["TFLOPS"], "TFLOPS", r["bits"], "bits", flush=True)


def collect(folders):
    seen, device, table = set(), None, []
    for folder in folders:
        build = (folder / "build.txt").read_text()
        mode = build.splitlines()[0]
        require(mode in EXPECTED and mode not in seen, "duplicate or unknown method")
        seen.add(mode)
        for n in SIZES:
            raw = (folder / f"{n}.txt").read_text()
            dev, rows = parse(raw, n, mode)
            require(device is None or dev == device, "GPU or versions differ")
            device = dev
            table.extend(rows)
    require("native" in seen and "gemmul8" in seen, "need native and GEMMul8 results")
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "measure", "collect"))
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    if args.action == "collect":
        output, *dirs = args.paths
        table = collect(dirs)
        with output.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        print(len(table), "verified rows in", output)
    else:
        folder, = args.paths
        run(folder.resolve(), args.action == "check")

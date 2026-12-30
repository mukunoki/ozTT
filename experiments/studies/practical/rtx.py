"""Run and check the practical RTX protocol. Every variant remains in the table."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RTX = HERE.parent / "rtx"
CASES = list(csv.DictReader((HERE / "inputs.csv").read_text().splitlines()))
GPU = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
REV = "dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def records(text, tag):
    return [
        dict(x.split("=", 1) for x in line.split(",")[1:])
        for line in text.splitlines()
        if line.startswith(tag + ",")
    ]


def check_input(raw, case):
    (op,) = records(raw, "OPERANDS")
    check(op == dict(case="random", **{k: case[k] for k in ("n", "ahash", "bhash")}), "wrong input")


def parse(raw, case, mode, oz=None):
    check_input(raw, case)
    check("uuid=" not in raw and "failed:" not in raw, "raw GPU UUID or failed call")
    n = int(case["n"])
    if mode == "ozfp4":
        check(oz and oz["gpu"] == GPU and oz["ozfp4"] == REV, "Oz-FP4 release or GPU")
        check(all(oz[k] == case[k] for k in ("n", "ahash", "bhash")), "Oz-FP4 input")
        rows = oz["results"]
        check([r["scheme"] for r in rows] == ["I", "II"], "missing scheme")
        for r, block in zip(rows, [256, 128]):
            check(r["physical_n"] == math.ceil(n / block) * block, "padding")
            check((r["p"] == 15 if block == 256 else r["moduli"] == 19), "configuration")
        device = None
    else:
        (device,) = records(raw, "DEVICE")
        check(device.pop("policy") == mode and device["name"] == GPU and device["cc"] == "12.0", "GPU")
        check(re.fullmatch("[0-9a-f]{64}", device["gpu_digest"]), "device digest")
        rows = records(raw, "BASELINE")
        if mode == "gemmul8":
            expected = [
                (b, str(c), str(fast))
                for fast in [0, 1]
                for b, counts in [("INT8", [14, 15, 16]), ("FP8", [10, 11, 12])]
                for c in counts
            ]
            check(
                [(r["backend"], r["moduli"], r["fastmode"]) for r in rows] == expected, "mode/count grid"
            )
            check(all(r["reuse"] == "0" and int(r["workspace"]) > 0 for r in rows), "reuse")
        else:
            check(mode == "native" and len(rows) == 1 and rows[0]["backend"] == "cuBLAS", "native")
        check(all(int(r["n"]) == n for r in rows), "timed size")
    errors = records(raw, "ERR")
    check(len(errors) == len(rows), "missing entrywise check")
    output = []
    for r, e in zip(rows, errors):
        ms, rel = float(r["ms"]), float(r["rel_fro"])
        maxerr = float(e["worst"])
        check(
            math.isfinite(ms)
            and ms > 0
            and int(r["iters"]) == 3
            and math.isfinite(float(r["warm_s"]))
            and float(r["warm_s"]) >= 10,
            "invalid timing",
        )
        check(
            e["device"] == r.get("backend", "Oz-FP4")
            and e["chash"] == r["chash"]
            and re.fullmatch("[a-f0-9]{16}", r["chash"]),
            "result hash",
        )
        check(
            math.isclose(float(e["fro"]), rel, rel_tol=1e-12)
            and rel > 0
            and abs(float(r["bits"]) + math.log2(rel)) < 0.00501,
            "norm check",
        )
        check(
            int(e["total"]) == n * n
            and int(e["zeros"]) == 0
            and math.isclose(float(e["gamma"]), n / (2**53 - n)),
            "scale check",
        )
        check(
            0 <= int(e["count"]) <= n * n
            and (int(e["count"]) > 0) == (maxerr > 1.0)
            and math.isfinite(maxerr)
            and maxerr >= 0
            and math.isclose(float(e["quad"]), maxerr, rel_tol=1e-6, abs_tol=1e-18),
            "componentwise check",
        )
        output.append(
            dict(
                **case,
                method=mode,
                backend=r.get("backend", r.get("scheme")),
                fastmode=r.get("fastmode", ""),
                moduli=r.get("moduli", ""),
                ms=ms,
                TFLOPS=2 * n**3 / (1e9 * ms),
                rel_fro=rel,
                bits=-math.log2(rel),
                worst=maxerr,
                violations=e["count"],
                chash=r["chash"],
                sha256=hashlib.sha256(raw.encode()).hexdigest(),
            )
        )
    return device, output


def execute(d, case, mode, repo, check_only):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OZ_", "OZ2_", "PRACTICAL_", "PAPER_", "CUBLAS_"))
    }
    check(not env.get("LD_PRELOAD"), "use an environment without BLAS interposition")
    env["PRACTICAL_SEED"] = case["seed"]
    env["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "0"
    if case["phi"] != "0":
        env["PRACTICAL_PHI"] = case["phi"]
    label = "{n}-{seed}-{phi}".format(**case)
    dest = d / "results" / mode
    dest.mkdir(exist_ok=True, parents=True)
    log = dest / (label + ".txt")
    js = dest / (label + ".json")
    if mode == "ozfp4":
        cmd = [
            sys.executable,
            "-B",
            RTX / "ozfp4.py",
            d / "ref.so",
            case["n"],
            "--input-hashes",
            case["ahash"],
            case["bhash"],
        ]
        if check_only:
            cmd += ["--check-only"]
        else:
            cmd += ["--repo", repo, "--output", js]
    else:
        exe = d / mode / "measure"
        info = (d / mode / "build.txt").read_text()
        check(
            hashlib.sha256(exe.read_bytes()).hexdigest() + "  measure" in info and "bounds.cpp" in info,
            "wrong build",
        )
        cmd = [exe, case["n"]]
        if check_only:
            env["PAPER_CHECK_INPUTS"] = "1"
    print(label, mode, "input check" if check_only else "measurement", flush=True)
    raw = subprocess.check_output(cmd, env=env, text=True)
    raw = re.sub(
        r",uuid=([0-9a-f]{32})$",
        lambda m: ",gpu_digest=" + hashlib.sha256(m[1].encode()).hexdigest(),
        raw,
        flags=re.MULTILINE,
    )
    check_input(raw, case)
    if check_only:
        return
    check("uuid=" not in raw, "UUID redaction")
    with log.open("x") as f:
        f.write(raw)
    parse(raw, case, mode, json.loads(js.read_text()) if mode == "ozfp4" else None)


def collect(directory, cases):
    table = []
    gpu = None
    for case in cases:
        label = "{n}-{seed}-{phi}".format(**case)
        for mode in ("native", "gemmul8", "ozfp4"):
            base = directory / mode / label
            raw = base.with_suffix(".txt").read_text()
            dev, rows = parse(
                raw,
                case,
                mode,
                json.loads(base.with_suffix(".json").read_text()) if mode == "ozfp4" else None,
            )
            if dev is not None:
                check(gpu is None or gpu == dev, "GPU changed")
                gpu = dev
            table.extend(rows)
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "run", "collect"])
    cli.add_argument("directory", type=Path)
    cli.add_argument("--repo", type=Path)
    cli.add_argument("--main", action="store_true", help="14080 only")
    args = cli.parse_args()
    d = args.directory.resolve()
    cases = CASES[:1] if args.main else CASES
    if args.mode == "collect":
        data = collect(d, cases)
        with (d / "metrics.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        print(len(data), "results")
    else:
        if args.mode == "run":
            check(args.repo and args.repo.is_dir(), "supply --repo for Oz-FP4")
        for case in cases:
            for mode in ("native", "gemmul8", "ozfp4"):
                output = d / "results" / mode / ("{n}-{seed}-{phi}.txt".format(**case))
                if args.mode == "run" and output.is_file():
                    print("previous output retained", output)
                    continue
                execute(d, case, mode, args.repo, args.mode == "check")

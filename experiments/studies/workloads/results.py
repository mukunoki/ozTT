#!/usr/bin/env python3
"""Rebuild joined tables from raw logs, or validate their tracked CSV and TeX."""

import argparse
import csv
import hashlib
import io
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from collect import fields, unique
from lib.oz_logs import timing_reasons
from lib.logparse import result_raw_rows

PHI = ("0.5", "1", "2", "4", "8")
CASES = (*PHI, "bike", "cancel")
SIZES = (3520, 7040, 14080)
GPU_CASES = [(3520, x) for x in CASES] + [(n, "uniform") for n in SIZES]
CSV = HERE / "results.csv"
TEX = HERE / "results.tex"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_or_check(path, content, write):
    if write:
        path.write_text(content)
    elif content != path.read_text():
        raise ValueError(f"{path.name} is stale")


def record(folder, tag):
    filename = (folder / f"{tag}.ok").read_text().strip()
    assert re.fullmatch(re.escape(tag) + r"(-[123])?\.log", filename)
    data = (folder / filename).read_bytes()
    return data.decode(), hashlib.sha256(data).hexdigest()


def operands(raw, case, n):
    op = fields(unique(raw, "OPERANDS"))
    assert int(op["n"]) == n
    assert op["case"] == (case if case in ("bike", "cancel", "positive") else "random")
    if case in PHI:
        assert f"OZ_PHI={case}" in raw.splitlines()[0].split()
    return op["ahash"], op["bhash"]


def baseline(folder, case, n, backend, policy=None):
    name = "gpu" if backend == "cuBLAS" else "cpu"
    raw, sha = record(folder, f"{name}-{n}-{case}")
    a, b = operands(raw, case, n)
    info = fields(unique(raw, "BASELINE"))
    assert "Reference: Dot2" in raw and info["backend"] == backend
    assert int(info["n"]) == n and float(info["warm_s"]) >= 10 and info["iters"] == "3"
    assert float(info["ms"]) > 0 and math.isfinite(float(info["ms"]))
    assert 0 < float(info["rel_fro"]) < math.inf and math.isfinite(float(info["warm_s"]))
    assert info["bits"] == f"{-math.log2(float(info['rel_fro'])):.2f}"
    assert re.fullmatch("[0-9a-f]{16}", info["chash"])
    device = unique(raw, "DEVICE")
    extra = {}
    if name == "cpu":
        assert "threads=8" in device and "0.3.20" in device and "SkylakeX" in device
    else:
        dev = fields(device)
        assert {"name", "cc", "driver", "runtime", "cublas"} <= dev.keys()
        assert re.fullmatch("[0-9a-f]{32}", dev["uuid"])
        assert dev["policy"] == policy
        if policy == "adp-requested":
            controls = fields(unique(raw, "EMULATION"))
            assert (controls["strategy"], controls["control"], controls["offset"]) == (
                "eager",
                "dynamic",
                "0",
            )
            # A library default, not a measurement of the precision used by this product.
            extra["pre_call_maxbits"] = int(controls["maxbits"])
        else:
            assert policy == "native" and "EMULATION," not in raw
    return dict(
        n=str(n),
        case=case,
        scheme=backend,
        ahash=a,
        bhash=b,
        device=device,
        chash=info["chash"],
        rel_fro=info["rel_fro"],
        bits=info["bits"],
        ms=info["ms"],
        warm_s=info["warm_s"],
        sha256=sha,
        **extra,
    )


def blackhole(root, case, scheme):
    fixed = case == "positive"
    n = 8192 if fixed else 3520
    area = root / "matched" if fixed else root if case in PHI else root / "extended"
    raw, sha = record(area / "log", f"{'fixed' if fixed else 'auto'}-{n}-{scheme}-{case}")
    cfg = fields(unique(raw, "CONFIG"))
    t = fields(unique(raw, "TELEM,stage=whole"))
    checks = fields(unique(raw, "WHOLE-CHECK"))
    assert all(checks[k] == "1" for k in ("filled", "identical", "sentinel", "post_timing", "counts"))
    assert int(checks["steps"]) == int(checks["expected"]) > 0
    assert not timing_reasons(raw, legacy=False, stages=["whole"])
    assert t["iters"] == "3" and float(t["warm_s"]) >= 10
    assert cfg["time_whole"] == "1" and cfg["timing"] == "steady" and cfg["knobs"] == "none"
    assert cfg["fmt"] == "bfp8" and cfg["scheme"] == scheme and cfg["verified"] == "1"
    assert cfg["probe"] == cfg["gemm_probe"] == "none" and cfg["seed"] == "7"
    assert int(re.search(r"temp_mC=(\d+)", raw)[1]) <= 60000
    tag = "ozaki_full" if scheme == "I" else "ozaki2_full"
    (result,) = result_raw_rows(raw, tag)
    assert [int(result[k]) for k in "MNK"] == [n, n, n]
    ck = fields(unique(raw, "CHECKSUM"))
    assert unique(raw, "VERIFY") == f"VERIFY,{tag},pass" and "[ref=Dot2]" in raw
    assert ck["chash"] == cfg["chash"]
    key = "p" if scheme == "I" else "b"
    assert cfg["auto_" + key] == ("0" if fixed else cfg[key])
    row = dict(
        n=str(n),
        case=case,
        scheme=scheme,
        device="p150a",
        chash=ck["chash"],
        rel_fro=ck["rel_fro"],
        bits=result["bits"],
        ms=cfg["whole_ms"],
        warm_s=t["warm_s"],
        drift_pct=t["drift_pct"],
        sha256=sha,
        products=cfg["npairs" if scheme == "I" else "ngemm"],
        grid=cfg["gemm_grid"],
    )
    row.update({k: cfg[k] for k in (["p"] if scheme == "I" else ["b", "s", "two_pass"])})
    if case in PHI:
        assert cfg["input"] == f"phi:{case}"
    else:
        row["ahash"], row["bhash"] = operands(raw, case, n)
    if not fixed:
        host, row["host_sha256"] = record(root / "extended/run/log", f"plan-{scheme}-{case}")
        a, b = operands(host, case, n)
        if case not in PHI:
            assert (row["ahash"], row["bhash"]) == (a, b)
        row.update(ahash=a, bhash=b)
        plans = [fields(x) for x in host.splitlines() if x.startswith("PLAN,")]
        assert len(plans) == 4 and all(all(cfg[k] == v for k, v in p.items()) for p in plans)
        trials = [fields(x) for x in host.splitlines() if x.startswith("HOST,")]
        assert [t["iter"] for t in trials] == list("0123")
        row["host_trials_ms"] = "|".join(t["ms"] for t in trials[1:])
    return row


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(
        out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def collect(root):
    data = []
    for case in CASES:
        data.extend(blackhole(root, case, s) for s in ("I", "II"))
        data.append(baseline(root / "extended/run/log", case, 3520, "OpenBLAS"))
    for n in SIZES:
        data.append(baseline(root / "extended/run/log", "uniform", n, "OpenBLAS"))
    data.extend(blackhole(root, "positive", s) for s in ("I", "II"))
    return data


def speed(r):
    return 2 * int(r["n"]) ** 3 / float(r["ms"]) / 1e9


def host(r):
    times = [float(v) for v in r["host_trials_ms"].split("|")]
    assert len(times) == 3 and min(times) > 0
    return mean(times)


def validate(rows):
    data = {(int(r["n"]), r["case"], r["scheme"]): r for r in rows}
    assert len(data) == len(rows) == 26
    assert all((n, "uniform", "OpenBLAS") in data for n in SIZES)
    earlier = {
        (r["input"][4:], r["scheme"]): r
        for r in read(HERE.parent / "exponent.csv")
        if r["series"] == "auto"
    }
    for (n, case, s), r in data.items():
        assert re.fullmatch("[0-9a-f]{64}", r["sha256"])
        assert r["bits"] == f"{-math.log2(float(r['rel_fro'])):.2f}"
        if s == "OpenBLAS":
            assert "0.3.20" in r["device"] and "SkylakeX" in r["device"] and "threads=8" in r["device"]
        assert float(r["warm_s"]) >= 10 and 0 < speed(r) < 1000
        assert all(re.fullmatch("[0-9a-f]{16}", r[k]) for k in ("ahash", "bhash", "chash"))
        if s in ("I", "II"):
            assert r["device"] == "p150a" and int(r["products"]) > 0
            assert abs(float(r["drift_pct"])) <= 2
            if case in PHI:
                for key in ("bits", "rel_fro", "chash", "products", "p", "b", "s", "two_pass"):
                    assert r.get(key, "") == earlier[case, s][key], (case, s, key)
            if case != "positive":
                assert host(r) > 0 and re.fullmatch("[0-9a-f]{64}", r["host_sha256"])
            else:
                if s == "I":
                    assert (r["p"], r["grid"]) == ("10", "8x10")
                else:
                    assert (r["b"], r["grid"]) == ("54", "8x8")
    for case in (*CASES, "positive"):
        n = 8192 if case == "positive" else 3520
        schemes = ("I", "II") if n == 8192 else ("I", "II", "OpenBLAS")
        for key in ("ahash", "bhash"):
            assert len({data[n, case, s][key] for s in schemes}) == 1
    return data


def tables(data):
    lines = []

    def macro(name, value):
        lines.append(r"\newcommand{\%s}{%s}" % (name, value))

    def rows(name, table):
        macro(name, "%\n" + "".join(" & ".join(row) + r" \\" + "\n" for row in table))

    def triple(r):
        return [r["bits"], f"{float(r['ms']):.2f}", f"{speed(r):.3f}"]

    def device(r):
        return [r["bits"], f"{host(r):.1f}", *triple(r)[1:]]

    names = {"bike": r"利用記録", "cancel": r"相殺"}
    timed = []
    for case in CASES:
        a, b, c = [data[3520, case, s] for s in ("I", "II", "OpenBLAS")]
        case_label = names.get(case, r"$\varphi=" + case + "$")
        timed.append(
            [
                case_label,
                a["p"],
                *device(a),
                b["b"],
                str(1 + int(b["two_pass"])),
                *device(b),
                *triple(c),
            ]
        )
    rows("TimedInputs", timed)
    bars = []
    for i, case in enumerate(("0.5", "8", "bike", "cancel")):
        a, b, c = [data[3520, case, s] for s in ("I", "II", "OpenBLAS")]
        name = names.get(case, r"$\varphi=" + case + "$")
        bars.append(
            r"\latencygroup{%d}{%s}{%.3f}{%s}{%.3f}{%s}{%s}"
            % (-1 - 12 * i, name, host(a), a["ms"], host(b), b["ms"], c["ms"])
        )
    macro("LatencyBars", "%\n" + "\n".join(bars) + "\n")
    fixed = []
    primary = {
        int(r["n"]): dict(r, ms=r["whole_ms"])
        for r in read(HERE.parent / "measurements.csv")
        if (r["series"], r["fmt"], r["scheme"]) == ("uniform", "bfp8", "II")
    }
    for n in SIZES:
        fixed.append([str(n), *triple(primary[n]), *triple(data[n, "uniform", "OpenBLAS"])])
    rows("UniformCompare", fixed)
    narrow = data[3520, "0.5", "II"]
    cpu = data[3520, "0.5", "OpenBLAS"]
    macro("NarrowIIMs", triple(narrow)[1])
    macro("NarrowCpuMs", triple(cpu)[1])
    macro("NarrowCpuBits", cpu["bits"])
    macro("NarrowReuse", math.floor(host(narrow) / float(narrow["ms"])) + 1)
    macro("CancelCpuBits", data[3520, "cancel", "OpenBLAS"]["bits"])
    for s in ("I", "II"):
        r = data[8192, "positive", s]
        for suffix, value in zip(("Bits", "Ms", "Perf"), triple(r)):
            macro("Positive" + s + suffix, value)
        for case, name in (("8", "Wide"), ("0.5", "Narrow"), ("bike", "Bike"), ("cancel", "Cancel")):
            r = data[3520, case, s]
            macro(name + s + "Cost", f"{host(r)+float(r['ms']):.1f}")
            macro(name + s + "Speed", f"{speed(r):.3f}")
            macro(name + s + "Bits", r["bits"])
    return "\n".join(lines) + "\n"


def check_gpu_inputs(exe, data):
    exe = exe.resolve(strict=True)
    for n, case in GPU_CASES:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OZ_", "PAPER_"))}
        env["PAPER_CHECK_INPUTS"] = "1"
        if case in PHI:
            env["OZ_PHI"] = case
        elif case != "uniform":
            env["PAPER_CASE"] = case
        raw = subprocess.check_output([exe, str(n)], cwd=exe.parent, env=env, text=True)
        op = fields(unique(raw, "OPERANDS"))
        reference = data[n, case, "OpenBLAS"]
        if int(op["n"]) != n or any(op[k] != reference[k] for k in ("ahash", "bhash")):
            raise ValueError(f"GPU host produced different inputs for {n}, {case}")
    print("Verified all 10 input pairs without a GPU.")


def compare_gpu(folder, data, policy):
    rows = []
    for n, case in GPU_CASES:
        g = baseline(folder, case, n, "cuBLAS", policy)
        same = data[n, case, "OpenBLAS"]
        if any(g[k] != same[k] for k in ("ahash", "bhash")):
            raise ValueError(f"input mismatch: {n}, {case}")
        g["tflops"] = f"{speed(g):.6f}"
        g["policy"] = policy
        rows.append(g)
    if len({row["device"] for row in rows}) != 1:
        raise ValueError("mixed GPU models or CUDA versions")
    return rows


def gpu_report(data, native, adp):
    batches = {native: compare_gpu(native, data, "native")}
    if adp:
        if adp.resolve() == native.resolve():
            raise ValueError("separate GPU log folders required")
        batches[adp] = compare_gpu(adp, data, "adp-requested")
        a, b = (fields(rows[0]["device"]) for rows in batches.values())
        if any(a[k] != b[k] for k in ("uuid", "name", "cc", "driver", "runtime", "cublas")):
            raise ValueError("different GPUs or software versions")
    fixed = {
        (int(r["n"]), r["scheme"]): dict(r, ms=r["whole_ms"])
        for r in read(HERE.parent / "measurements.csv")
        if (r["series"], r["fmt"]) == ("uniform", "bfp8")
    }
    summary = []
    for matched in zip(*batches.values(), strict=True):
        n, case = int(matched[0]["n"]), matched[0]["case"]
        cpu = data[n, case, "OpenBLAS"]
        methods = [("OpenBLAS", cpu)]
        for scheme in ("I", "II"):
            r = fixed[n, scheme] if case == "uniform" else data[n, case, scheme]
            methods.append(("p150a-" + scheme, r))
        methods.extend(("cuBLAS-" + g["policy"], g) for g in matched)
        for method, r in methods:
            summary.append(
                dict(
                    n=n,
                    case=case,
                    method=method,
                    ms=r["ms"],
                    TFLOPS=f"{speed(r):.6f}",
                    bits=r["bits"],
                    rel_fro=r["rel_fro"],
                    reached53=int(float(r["rel_fro"]) <= 2**-53),
                    host_selection_ms=f"{host(r):.4f}" if r.get("host_trials_ms") else "",
                    sha256=r["sha256"],
                )
            )
    for folder, rows in batches.items():
        (folder / "gpu.csv").write_text(csv_text(rows))
    (native / "comparison.csv").write_text(csv_text(summary))
    print(f"Verified {len(batches)} GPU policies and 10 input pairs per policy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, help="recheck hashes, stable timings, selection and verification logs"
    )
    parser.add_argument("--write", action="store_true", help="regenerate CSV/TeX")
    parser.add_argument(
        "--output", type=Path, help="store a new run separately from the paper with --raw --write"
    )
    parser.add_argument("--gpu", type=Path, help="compare a directory of cuBLAS logs with the CPU inputs")
    parser.add_argument(
        "--gpu-adp", type=Path, help="also check a separate run requesting dynamic emulation"
    )
    parser.add_argument(
        "--check-gpu-inputs", type=Path, help="run the compiled GPU program in host-only mode"
    )
    args = parser.parse_args()
    if args.gpu_adp and not args.gpu:
        parser.error("--gpu-adp requires --gpu")
    if args.output and not (args.raw and args.write):
        parser.error("--output requires --raw and --write")
    rows = collect(args.raw) if args.raw else read(CSV)
    data = validate(rows)
    out = args.output or HERE
    if args.output:
        out.mkdir(parents=True, exist_ok=False)
    if args.raw:
        write_or_check(out / CSV.name, csv_text(rows), args.write)
    write_or_check(out / TEX.name, tables(data), args.write)
    if args.check_gpu_inputs:
        check_gpu_inputs(args.check_gpu_inputs, data)
    if args.gpu:
        gpu_report(data, args.gpu, args.gpu_adp)
    print("PASS: 16 Blackhole, 10 OpenBLAS, 14 timed host plans, 10 prior output hashes")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assert checks must be enabled")
    main()

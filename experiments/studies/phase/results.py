"""Validate the phase repeats and emit values for both manuscripts."""
import argparse
import csv
import io
import math
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check import gemm, perf
from collect import extract, fields
from boundary import verify as verify_boundary

# A fresh process per condition per round. Scheme I and II run separately.
MODES = {"tile": ("I", "bfp8"), "lreg": ("I", "bfp8"),
         "bf16": ("II", "bf16"), "fp16": ("II", "fp16"), "fp8": ("II", "fp8")}
PLAN = ("p radix b s two_pass products bw shape bands fidelity nout mid_fold fused_sq "
        "horner residue16 gemm_calls steps moduli").split()


def collect(root):
    sys.path.insert(0, str(root / "run" / "scripts"))
    for rnd in (1, 2, 3):
        for mode, (scheme, fmt) in MODES.items():
            stem = f"r{rnd}-{mode}"
            name = (root / "phase" / f"{stem}.ok").read_text().strip()
            assert re.fullmatch(stem + r"-[123]\.log", name)
            path = root / "phase" / name
            knobs = "OZ_NO_LREG" if mode == "tile" else "none"
            r = extract(path, "phase", scheme, fmt, 14080, verified=False, expected_knobs=knobs)
            raw = path.read_text()
            records = [fields(s) for s in raw.splitlines() if s.startswith("TELEM,")]
            telem = {row["stage"]: row for row in records}
            assert len(records) == len(telem)
            g = telem["gemm"]
            assert g["board_power_limit"] == "300"
            assert g["group"] == ("gemm" if scheme == "II" else "sweep")
            if scheme == "II":
                # Each interval covers three consecutive launches of the same workload.
                iv = [fields(s) for s in raw.splitlines() if s.startswith("TELEMIV,stage=gemm,")]
                count = int(r["gemm_calls"])
                assert [int(v["k"]) for v in iv] == list(range(count))
                assert int(g["calls"]) == count
                assert int(g["iters"]) == count * 3
                assert abs(sum(float(v["dur_ms"]) for v in iv)/3 - float(r["gemm_ms"])) < 0.1
            else:
                assert g["calls"] == "3"
            # For I the clock stability criterion applies to the GEMM/reconstruction loop.
            yield dict(round=rnd, mode=mode, knobs=knobs,
                       **{k: r[k] for k in ("scheme", "fmt", "n", "input", "chash", *PLAN,
                                          "slice_ms", "gemm_ms", "compose_ms", "recon_ms",
                                          "whole_ms", "gemm_MHz", "whole_MHz", "warm_s", "drift_pct")},
                       group=g["group"], group_drift_pct=telem[g["group"]]["drift_pct"],
                       rewarms=g["rewarms"], arb_top=g["arb_top"],
                       log=name, sha256=r["sha256"])


def serialize(rows):
    rows = list(rows)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def primary():
    with (HERE.parent / "measurements.csv").open() as f:
        return {(r["scheme"], r["fmt"]): r for r in csv.DictReader(f)
                if r["n"] == "14080" and r["series"] == "uniform"}


def validate(rows, main):
    assert len(rows) == len({r["sha256"] for r in rows}) == 3 * len(MODES)
    data = {(r["mode"], int(r["round"])): r for r in rows}
    assert set(data) == {(m, i) for m in MODES for i in (1, 2, 3)}
    for (mode, rnd), r in data.items():
        ref = main[MODES[mode]]
        assert all(r[k] == ref[k] for k in (*PLAN, "input", "chash", "scheme", "fmt", "n"))
        assert float(ref["bits"]) >= 53 and r["sha256"] != ref["sha256"]
        assert re.fullmatch(f"r{rnd}-{mode}-[123]" + r"\.log", r["log"])
        assert re.fullmatch("[0-9a-f]{64}", r["sha256"])
        assert r["knobs"] == ("OZ_NO_LREG" if mode == "tile" else "none")
        assert r["group"] == ("gemm" if r["scheme"] == "II" else "sweep")
        assert r["arb_top"] == "Doppler" and int(r["rewarms"]) >= 0
        assert float(r["warm_s"]) >= 10
        composition = float(r["compose_ms"])
        assert (composition > 0 if mode == "fp8" else composition == 0)
        assert all(abs(float(r[k])) <= 2 for k in ("drift_pct", "group_drift_pct"))
        assert all(0 < float(r[k]) <= 1350 for k in ("gemm_MHz", "whole_MHz"))
        assert all(float(r[k]) > 0 for k in ("slice_ms", "gemm_ms", "recon_ms", "whole_ms"))
    return {mode: [data[mode, j] for j in (1, 2, 3)] for mode in MODES}


def report(data, main):
    values = {}
    for mode, prefix in (("tile", "Tile"), ("lreg", "Lreg")):
        rows = data[mode]
        for suffix, key in (("Split", "slice_ms"), ("Recon", "recon_ms"),
                            ("Clock", "gemm_MHz"), ("Whole", "whole_ms"), ("Gemm", "gemm_ms")):
            values[prefix + suffix] = f"{median(float(r[key]) for r in rows):.0f}"
        values[prefix + "Rate"] = f"{median(map(gemm, rows)):.1f}"

    def cycles(r):
        return float(r["gemm_ms"]) * float(r["gemm_MHz"])

    # Compare paired trials, not a product of two independent medians.
    pairs = list(zip(data["tile"], data["lreg"]))
    cycle_change = max(abs(cycles(b)/cycles(a)-1) for a, b in pairs)
    # Report upper bounds rounded outwards, since both manuscripts say "within".
    values["MaxCycleDelta"] = f"{math.ceil(10000*cycle_change)/100:.2f}"
    for mode, prefix in (("bf16", "Bf"), ("fp16", "Fp"), ("fp8", "Eight")):
        # The paper reports the spread across all four processes per format.
        rates = [gemm(main[MODES[mode]]), *map(gemm, data[mode])]
        values[prefix + "AllRates"] = f"{min(rates):.1f}--{max(rates):.1f}"
        if mode == "fp8":
            calls = [perf(main[MODES[mode]]), *map(perf, data[mode])]
            values[prefix + "AllPerf"] = f"{min(calls):.3f}--{max(calls):.3f}"
        for suffix, func, precision in (("Rate", gemm, 1), ("Perf", perf, 3)):
            xs = list(map(func, data[mode]))
            key = prefix + suffix
            values[key] = f"{median(xs):.{precision}f}"
            values[key + "Range"] = f"{min(xs):.{precision}f}--{max(xs):.{precision}f}"
    delta = max(abs(perf(r)/perf(main[MODES[mode]])-1)
                for mode in ("bf16", "fp16") for r in data[mode])
    values["MaxPerfDelta"] = f"{math.ceil(1000*delta)/10:.1f}"
    return "".join(r"\newcommand{\Phase%s}{%s}" % pair + "\n" for pair in values.items())


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, help="re-extract and check against the original measurements")
    ap.add_argument("--write", action="store_true", help="write CSV (with --logs) and TeX")
    args = ap.parse_args()
    verify_boundary()
    raw = HERE / "timings.csv"
    tex = HERE / "values.tex"
    content = serialize(collect(args.logs)) if args.logs else raw.read_text()
    main = primary()
    data = validate(list(csv.DictReader(io.StringIO(content))), main)
    text = report(data, main)
    if args.write:
        if args.logs:
            raw.write_text(content)
        tex.write_text(text)
    elif content != raw.read_text() or text != tex.read_text():
        raise SystemExit("Phase timings differ from stored results. Check CSV, TeX and logs.")
    print(f"{3 * len(MODES)} phase measurements checked against the uniform sweep.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without Python optimization.")
    run()

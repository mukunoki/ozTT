"""Generate the shared tables and charts from the verified v2 data."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

if __package__:
    from .rtx.run import collect
    from .practical.verify import verify
    from .practical import wide
else:
    from rtx.run import collect
    from practical.verify import verify
    from practical import wide

ROOT = Path(__file__).resolve().parent
SIZES = (3520, 7040, 14080)
FORMATS = {"bf16": "BF16", "fp16": "FP16", "fp32": "TF32", "fp8": "FP8",
           "int8": "INT8", "bfp2": "BFP2", "bfp4": "BFP4", "bfp8": "BFP8"}


def read(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))


def table(name, rows):
    return "\\newcommand{\\" + name + "}{%\n" + "".join(
        " & ".join(map(str, row)) + r" \\" + "\n" for row in rows
    ) + "}\n"


def sweep():
    data = {(r["fmt"], r["scheme"], int(r["n"])): r for r in read("measurements.csv")
            if r["series"] == "uniform"}
    assert len(data) == 48
    n = SIZES[-1]
    rows = []
    for fmt, label in FORMATS.items():
        first = data[fmt, "I", n]
        row = [label, int(first["radix"]) // 2, first["p"]]
        for scheme in ("I", "II"):
            r = data[fmt, scheme, n]
            rate = 2 * n**3 * int(r["products"]) / float(r["gemm_ms"]) / 1e9
            if scheme == "II":
                assert int(r["s"]) == len(r["moduli"].split(","))
                row.extend([r["s"], r["products"], r["nout"], f"{rate:.1f}"])
            else:
                row.extend([r["products"], f"{rate:.1f}"])
            for size in SIZES:
                a = data[fmt, scheme, size]
                assert abs(float(a["drift_pct"])) <= 2 and float(a["bits"]) >= 53
                speed = 2 * size**3 / float(a["whole_ms"]) / 1e9
                row.append(f"{speed:.3f}")
        rows.append(row)
    # One printed value drives both the number and the bar in each TFLOPS cell.
    for col in (5, 6, 7, 12, 13, 14):
        best = max(float(row[col]) for row in rows)
        for row in rows:
            speed = row[col]
            assert 0 <= float(speed) <= 9, "Check the common TFLOPS scale in Table I"
            emphasis = r"[\bfseries]" if float(speed) == best else ""
            row[col] = r"\sweepcell%s{%s}" % (emphasis, speed)
    # These configurations underpin the interpretation of P and W in Section VI.
    bf, fp, block, tf, four = (data[f, "II", n] for f in ("bf16", "fp16", "bfp8", "fp32", "bfp4"))
    assert bf["moduli"] == fp["moduli"] == block["moduli"]
    assert (bf["nout"], fp["nout"], block["nout"]) == ("22", "22", "15")
    assert (bf["horner"], fp["horner"], block["horner"]) == ("0", "0", "7")
    assert tf["moduli"].count("*") == int(tf["s"]) == 11 and tf["products"] == "33"
    assert (four["moduli"].count("*"), four["moduli"].count("k"), four["moduli"].count("w")) == (4, 6, 7)
    assert four["products"] == "58"
    assert round(float(bf["gemm_ms"])) == 841 and round(float(bf["whole_ms"])) == 824
    assert data["int8", "II", n]["gemm_MHz"] == "1109.5"
    bf_trials = [bf] + [r for r in read("phase/timings.csv") if r["mode"] == "bf16"]
    assert len(bf_trials) == 4 and bf["gemm_MHz"] == "1016.8"
    assert all(float(r["gemm_ms"]) < float(bf["gemm_ms"]) and
               float(r["gemm_MHz"]) < float(bf["gemm_MHz"]) for r in bf_trials[1:])
    opening = []
    for i, fmt in enumerate(("int8", "bfp4", "bfp8")):
        r = data[fmt, "II", n]
        assert r["bits"] == "54.23"
        count = int(r["products"])
        ms = float(r["gemm_ms"])
        rate = 2 * n**3 * count / ms / 1e9
        label = FORMATS[fmt] + (r"\_b" if fmt.startswith("bfp") else "")
        args = [-7 * i, label, count, f"{rate:.1f}", round(ms)]
        opening.append(r"\productbar" + "".join("{%s}" % s for s in args))
    bars = []
    for i, (scheme, fmt) in enumerate([("I", "bfp8"), ("II", "bfp4"), ("II", "int8"),
                                       ("II", "fp8"), ("II", "bfp8")]):
        r = data[fmt, scheme, n]
        parts = [float(r[k + "_ms"]) for k in ("slice", "gemm", "compose", "recon")]
        stops = [round(sum(parts[:k+1]) / 10, 3) for k in range(4)]
        args = [i, scheme + " " + FORMATS[fmt], *stops, round(parts[1])]
        bars.append(r"\phasebar" + "".join("{%s}" % s for s in args))
    return (table("SweepRows", rows)
            + "\\newcommand{\\ProductBars}{%\n" + "\n".join(opening) + "\n}\n"
            + "\\newcommand{\\PhaseBars}{%\n" + "\n".join(bars) + "\n}\n")


def accuracy():
    cases = [("Uniform", ("uniform",)), (r"$\varphi=0.5,1,2$", ("0.5", "1", "2")),
             (r"$\varphi=4$", ("4",)), (r"$\varphi=8$", ("8",)),
             ("Cancellation", ("cancel",)), ("Bike", ("bike",)), ("Power", ("power",))]
    paired = {}

    def insert(rows, field):
        for r in rows:
            key = r["ahash"], r["bhash"]
            assert key not in paired
            paired[key] = [r["case"], float(r[field])]

    def match(rows, field):
        for r in rows:
            values = paired[r["ahash"], r["bhash"]]
            assert len(values) == 2 and values[0] == r["case"]
            values.append(float(r[field]))

    insert(read("robustness/cpu.csv"), "rel_fro")
    match([r for r in read("robustness/accuracy.csv")
           if r["scheme"] == "II" and r["policy"] == "current"], "rel_fro")
    for folder in ("series", "host"):
        data = [r for r in read(folder + "/items.csv") if r["round"] == "0"]
        insert([r for r in data if r["policy"] == "cpu"], "rel")
        match([r for r in data if r["policy"] == "each"], "rel")
    assert len(paired) == 62
    rows = []
    for name, keys in cases:
        samples = [(a, b) for c, a, b in paired.values() if c in keys]
        rows.append([name, len(samples), f"{-math.log2(max(a for a, b in samples)):.2f}",
                     f"{-math.log2(max(b for a, b in samples)):.2f}",
                     sum(b <= 2**-53 for a, b in samples),
                     sum(b <= min(a, 2**-53) for a, b in samples)])
    assert [sum(r[i] for r in rows) for i in (1, 4, 5)] == [62, 62, 52]
    return table("AccuracyRows", rows)


def chart(name, command, rows):
    """Pass the printed measurements directly to the TikZ bar drawing command."""
    lines = ["\\" + command + "".join("{%s}" % value for value in row) for row in rows]
    return "\\newcommand{\\" + name + "}{%\n" + "\n".join(lines) + "\n}\n"


def gpu_comparison():
    """Compare measured full calls, keeping the actual error for every method."""
    folder = ROOT / "rtx/results/20261223-024446"
    # The ADP diagnostic logs failed the mode check. Exclude them.
    rows = collect([folder / "native", folder / "gemmul8"])
    assert len(rows) == 21
    assert [{k: str(v) for k, v in r.items()} for r in rows] == read(folder / "summary.csv")
    gpu = {(int(r["n"]), r["method"], r["num_moduli"]): r for r in rows}
    tt = {(int(r["n"]), r["scheme"], r["fmt"]): r for r in read("measurements.csv")
          if r["series"] == "uniform"}
    trial = verify()
    cpu = {int(r["n"]): r for r in read("workloads/results.csv")
           if r["case"] == "uniform" and r["scheme"] == "OpenBLAS"}
    fp4, ratios = {}, {}
    for n in SIZES:
        oz = json.loads((folder / "ozfp4" / f"{n}.json").read_text())
        native = gpu[n, "cuBLAS-FP64", ""]
        for key in (("GEMMul8-INT8", "15"), ("GEMMul8-FP8", "11")):
            g = gpu[(n,) + key]
            assert all(g[k] == native[k] == cpu[n][k] for k in ("ahash", "bhash"))
            assert float(g["rel_fro"]) < min(float(r["rel_fro"]) for r in (native, cpu[n]))
        assert oz["case"] == "random" and int(oz["n"]) == n
        assert all(oz[k] == native[k] for k in ("ahash", "bhash"))
        assert oz["gpu"] == "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
        assert oz["torch"] == "2.11.0+cu130" and oz["triton"] == "3.6.0"
        assert oz["ozfp4"] == "dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f"
        assert [r["scheme"] for r in oz["results"]] == ["I", "II"]
        for r in oz["results"]:
            scheme = r["scheme"]
            block = 256 if scheme == "I" else 128
            assert r["physical_n"] == math.ceil(n / block) * block
            assert r["warm_s"] >= 10 and r["iters"] == 3
            assert math.isclose(r["TFLOPS"], 2 * n**3 / (1e9 * r["ms"]))
            assert math.isclose(r["bits"], -math.log2(r["rel_fro"]))
            assert r["reached53"] and r["rel_fro"] <= 2**-53
            p150a = tt[n, scheme, "bfp8"]
            assert float(p150a["rel_fro"]) <= 2**-53
            assert float(p150a["whole_ms"]) > r["ms"]
            fp4[n, scheme] = r
        # Check the statement about the larger GPU lead for scheme II at every size.
        ratios[n] = tuple(float(tt[n, s, "bfp8"]["whole_ms"]) / fp4[n, s]["ms"]
                          for s in ("I", "II"))
        assert ratios[n][1] > ratios[n][0]

    n = SIZES[-1]

    def values(ms, rel):
        rate = 2 * n**3 / (1e9 * float(ms))
        return [f"{rate:.3f}", f"{float(ms):.2f}", f"{-math.log2(float(rel)):.2f}"]

    pairs = []
    for i, scheme in enumerate(("I", "II")):
        a, b = tt[n, scheme, "bfp8"], fp4[n, scheme]
        assert b["physical_n"] == n
        # Oz-FP4 multiplies all digit pairs or four pairs per modulus.
        products = b["p"]**2 if scheme == "I" else 4 * b["moduli"]
        assert (int(a["products"]), products) == [(55, 225), (30, 76)][i]
        pairs.append((2*i, "p150a", "BFP8", a["products"], *values(a["whole_ms"], a["rel_fro"])))
        pairs.append((2*i+1, "RTX", "Oz-FP4", products, *values(b["ms"], b["rel_fro"])))
    assert all(row[-1] == "54.23" and 0 < float(row[-3]) <= 16 for row in pairs)
    gain_gpu = fp4[n, "I"]["ms"] / fp4[n, "II"]["ms"]
    gain_tt = float(tt[n, "I", "bfp8"]["whole_ms"]) / float(tt[n, "II", "bfp8"]["whole_ms"])

    # Show the largest number of moduli tested per backend. Neither met
    # the target at n=14080. Both produced the same output hash.
    others = []
    for i, (method, count) in enumerate((("GEMMul8-INT8", "15"), ("GEMMul8-FP8", "11"), ("cuBLAS-FP64", ""))):
        r = gpu[n, method, count]
        assert float(r["rel_fro"]) == min(float(run["rel_fro"]) for run in rows
                                          if int(run["n"]) == n and run["method"] == method)
        assert float(r["rel_fro"]) > 2**-53
        others.append((i, *method.split("-"), count, *values(r["ms"], r["rel_fro"])))
    assert all(r["reached53"] == 0 for r in rows if int(r["n"]) == n)
    assert others[0][-1] == others[1][-1] == "52.66"
    assert gpu[n, "GEMMul8-INT8", "15"]["chash"] == gpu[n, "GEMMul8-FP8", "11"]["chash"]
    assert float(others[0][-3]) > float(others[1][-3])
    assert float(tt[n, "II", "int8"]["whole_ms"]) > float(tt[n, "II", "fp8"]["whole_ms"])
    bars = []
    for i, scheme in enumerate(("I", "II")):
        t = trial[scheme]
        assert all(t[k] == cpu[n][k] for k in ("ahash", "bhash"))
        assert t["cpu_hash"] == cpu[n]["chash"]
        assert int(t["products"]) == [45, 29][i]
        param = ["p", "b"][i]
        a = tt[n, scheme, "bfp8"]
        for w, perf in [(a[param], pairs[2*i][-3:]), (t["width"], values(t["whole_ms"], t["rel"]))]:
            bars.append((len(bars), "p150a", "BFP8", "$%s{=}%s$" % (param, w), *perf))
        choice = "$p{=}15$" if i == 0 else "$s{=}19$"
        bars.append((len(bars), "RTX", "Oz-FP4", choice, *pairs[2*i+1][-3:]))
    for _, name, fmt, count, *perf in others:
        bars.append((len(bars), "RTX", name + " " + fmt, "$s{=}%s$" % count if count else "", *perf))
    assert len(bars) == 9 and all(0 < float(r[-3]) <= 40 for r in bars)
    ratio = float(trial["II"]["whole_ms"]) / float(gpu[n, "GEMMul8-INT8", "15"]["ms"])
    gain = 100 * (1 - float(trial["I"]["whole_ms"]) / float(tt[n, "I", "bfp8"]["whole_ms"]))
    assert trial["II"]["width"] == "52"
    matched_rate, _, matched_bits = values(trial["II"]["whole_ms"], trial["II"]["rel"])
    return (chart("DeviceRows", "devicebar", bars)
            + "\\newcommand{\\UniformSeconds}{%.3f}\n" % (float(tt[n, "II", "bfp8"]["whole_ms"]) / 1000)
            + "\\newcommand{\\MatchedSeconds}{%.3f}\n" % (float(trial["II"]["whole_ms"]) / 1000)
            + "\\newcommand{\\MatchedRate}{%s}\n\\newcommand{\\MatchedBits}{%s}\n" % (matched_rate, matched_bits)
            + "\\newcommand{\\GemmulRatio}{%.2f}\n\\newcommand{\\DigitSaving}{%.1f}\n" % (ratio, gain)
            + "\\newcommand{\\RtxRatioI}{%.2f}\n\\newcommand{\\RtxRatioII}{%.2f}\n" % ratios[n]
            + "\\newcommand{\\RtxSchemeGain}{%.2f}\n\\newcommand{\\TtSchemeGain}{%.2f}\n" % (gain_gpu, gain_tt))


def wide_comparison():
    # Section VII-D. The small runs use a median across seeds. Each large
    # timing uses seed 7 and the mean of three steady calls.
    data = wide.verify()
    assert wide.SEEDS == (7, 23, 24, 25, 26, 27, 28, 29)
    assert all(r["fmt"] == "bfp8" and r["phi"] == "8" for r in data)

    def small_rate(driver, width):
        trials = [r for r in data if r["n"] == "3520" and r["mode"] == "steady"
                  and r["driver"] == driver and r["width"] == width]
        assert sorted(int(r["seed"]) for r in trials) == [7, 23, 24]
        return 2 * 3520**3 / (1e9 * median(float(r["whole_ms"]) for r in trials))

    large = sorted((r for r in data if r["n"] == "14080" and r["mode"] == "steady"),
                   key=lambda r: (r["scheme"], int(r["width"]), r["driver"] == "norm"))
    assert len(large) == 5 and all(r["seed"] == "7" and r["mode"] == "steady" for r in large)
    (bits,) = {f"{float(r['bits']):.2f}" for r in large}
    base, scaled = large[-2:]
    # wide.rows also matches the individual moduli and operand hashes.
    for r in (base, scaled):
        assert (r["width"], r["moduli"], r["products"]) == ("120", "23", "71")
    assert abs(float(scaled["whole_ms"]) / float(base["whole_ms"]) - 1) < 0.01
    change = float(base["worst"]) / float(scaled["worst"])
    rows = []
    for r in large:
        param = "p" if r["scheme"] == "I" else "b"
        mark = r"$^{*}$" if r["driver"] == "norm" else ""
        label = "%s%s, $%s=%s$" % (r["scheme"], mark, param, r["width"])
        rows.append((label, r["products"], f"{float(r['TFLOPS']):.3f}",
                     r["violations"], f"{float(r['worst']):.3g}"))
    cold = [r for r in data if r["n"] == "14080" and r["mode"] == "cold"]
    steps = {r["driver"]: r for r in cold if r["seed"] == "7"}
    grid_count = int(steps["grid"]["violations"])
    assert grid_count > int(base["violations"])
    assert grid_count == int(steps["shift"]["violations"])
    assert steps["grid"]["worst"] == steps["shift"]["worst"]
    assert float(steps["shift"]["worst"]) > float(scaled["worst"])
    shift = f"{float(steps['shift']['worst']):.3g}"
    if "e" in shift:
        factor, power = shift.split("e")
        shift = factor + r"\times 10^{" + str(int(power)) + "}"
    held = [r for r in cold if r["driver"] == "norm"]
    assert len(large) + len(cold) == 14 and len(held) == 5
    return (table("WideRows", rows)
            + "\\newcommand{\\WideRateI}{%.3f}\n" % small_rate("extended", "19")
            + "\\newcommand{\\WideRateII}{%.3f}\n" % small_rate("six5", "112")
            + "\\newcommand{\\WideLargeBits}{%s}\n" % bits
            + "\\newcommand{\\WideStarSpeed}{%.3f}\n" % float(scaled["TFLOPS"])
            + "\\newcommand{\\WideStarSeconds}{%.3f}\n" % (float(scaled["whole_ms"]) / 1000)
            + "\\newcommand{\\WideGridCount}{%s}\n" % f"{grid_count:,}"
            + "\\newcommand{\\WideShiftRatio}{%s}\n" % shift
            + "\\newcommand{\\WideBaseRatio}{%.3g}\n" % float(base["worst"])
            + "\\newcommand{\\WideFineRatio}{%.3f}\n" % float(steps["fine"]["worst"])
            + "\\newcommand{\\WideFinalRatio}{%.3g}\n" % float(scaled["worst"])
            + "\\newcommand{\\WideHeldWorst}{%.3f}\n" % max(float(r["worst"]) for r in held)
            + "\\newcommand{\\WideReduction}{%.0f}\n" % change)


def translate():
    # Keep exactly the rounded values used in the long version.
    def rows(path, name, count):
        text = (ROOT / path).read_text()
        body = text.split(r"\newcommand{" + "\\" + name + "}", 1)[1].split("\n}", 1)[0]
        parts = [line.split("&") for line in body.splitlines() if "&" in line]
        assert len(parts) == count
        return [[field.strip() for field in line] for line in parts]

    schedules = rows("robustness/manuscript.tex", "StudyModes", 8)[:4]
    flags = {"有": "Yes", "無": "No"}
    assert [row[3] for row in schedules] == ["15", "22", "22", "28"]
    trials = read("robustness/ablation.csv")
    for row, mode in zip(schedules, ("full", "horner", "fuse", "plain"), strict=True):
        row[:3] = [flags[value] for value in row[:3]]
        runs = [r for r in trials if r["mode"] == mode]
        assert len(runs) == 3 and {r["round"] for r in runs} == {"1", "2", "3"}
        assert all(r["nout"] == row[3] for r in runs)
        assert f"{median(float(r['whole_ms']) for r in runs):.1f}" == row[6]
        row.insert(6, f"{median(float(r['whole_MHz']) for r in runs):.1f}")
    host = rows("host/results.tex", "HostFixedRows", 4)
    assert [row[1] for row in host] == ["I", "II"] * 2
    assert [row[0] for row in host] == ["一様", "", r"$\varphi=4$", ""]
    plans = (r"$p=10$", r"$b=54,\ r=1$",
             r"$p=\SeriesWidthI$", r"$b=\SeriesWidthII,\ r=\SeriesPasses$")
    for i, (row, plan) in enumerate(zip(host, plans, strict=True)):
        assert row[2] == "---"  # No selector inside the timed interval.
        row[0] = i
        row[2] = plan
        assert all(0 < float(v) <= 3 for v in row[3:7])
        row[-1] = row[-1].removesuffix(r"\\").strip()
        # The three phases and the total are independently rounded to 1 ms.
        assert abs(sum(map(float, row[3:6])) - float(row[6])) <= 0.0021
    schedule_rows = [[v.removesuffix(r"\\").strip() for v in row] for row in schedules]
    assert schedule_rows[1][:4] == ["Yes", "Yes", "No", "22"]
    each = [r for r in read("host/paired.csv") if r["policy"] == "each"]
    assert len(each) == 12
    each_rate = 2 * SIZES[-1]**3 / (mean(float(r["total"]) for r in each) * 1e9)
    return (table("ScheduleRows", schedule_rows)
            + "\\newcommand{\\NoHornerRate}{%s}\n" % schedule_rows[1][-1]
            + "\\newcommand{\\HostEachRate}{%.3f}\n" % each_rate
            + chart("HostBars", "hostbar", host))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    path = ROOT / "conference.tex"
    contents = ("% Generated by conference.py --write.\n" + sweep() + accuracy()
                + translate() + gpu_comparison() + wide_comparison())
    if cli.parse_args().write:
        path.write_text(contents)
    elif path.read_text() != contents:
        raise SystemExit("Stale v2 tables or figures. Regenerate with conference.py --write")
    print("v2 tables and figures checked (48 uniform runs, 62 distinct accuracy inputs, "
          "115 full-output checks, 45 wide-input runs, 27 RTX runs).")

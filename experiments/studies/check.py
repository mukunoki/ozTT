"""Validate the format sweep and regenerate the numerical inputs to tables and plots."""
import argparse
import csv
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "results/figures"
SIZES = (3520, 7040, 14080)
FORMATS = {
    "bf16": ("BF16", 32), "fp16": ("FP16", 32), "fp32": ("TF32", 32),
    "bfp8": (r"BFP8\_b", 32), "fp8": ("FP8", 16), "int8": ("INT8", 127),
    "bfp4": (r"BFP4\_b", 7), "bfp2": (r"BFP2\_b", 1),
}
PEAK = 110 * 4096 * 1.35 / 1000  # TOPS


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def perf(r, field="whole_ms"):
    return 2 * int(r["n"])**3 / 1e9 / float(r[field])


def phase_total(r):
    return sum(float(r[k + "_ms"]) for k in ("slice", "gemm", "compose", "recon"))


def gemm(r):
    return perf(r, "gemm_ms") * int(r["products"])


def peak(r):
    return PEAK / (4 if r["fmt"] == "int8" else 1)


def moduli(r):
    kinds = Counter()
    product = 1
    for part in r["moduli"].split(","):
        m, suffix = re.fullmatch(r"(\d+)(\D.*)?", part).groups()
        assert math.gcd(product, int(m)) == 1
        product *= int(m)
        if suffix in ("*", "s"):
            kind = "S"
        elif suffix in ("S", None):
            kind = "N"
        elif suffix.startswith("k"):
            kind = "Ka"
        elif suffix == "w":
            kind = "B2"
        else:
            assert suffix.startswith("b")
            kind = suffix.upper()
        kinds[kind] += 1
    assert sum(kinds.values()) == int(r["s"])
    assert product > 2 * int(r["n"]) * 2**(2*int(r["b"]))
    labels = ("S", "N", "Ka", "B5", "B4", "B3", "B2")
    assert not set(kinds).difference(labels)
    return "+".join(str(kinds[k]) + k for k in labels if kinds[k])


def validate(rows):
    uniform = [r for r in rows if r["series"] == "uniform"]
    repeat = [r for r in rows if r["series"] == "repeat"]
    assert len(uniform) == 48 and len(repeat) == 3 and len(rows) == 51
    assert len({r["sha256"] for r in rows}) == len(rows)
    data = {(r["scheme"], r["fmt"], int(r["n"])): r for r in uniform}
    assert set(data) == {(s, fmt, n) for s in ("I", "II") for fmt in FORMATS for n in SIZES}
    main = data["II", "bfp8", 14080]
    for r in rows:
        assert r["input"] == "uniform" and r["fidelity"] == ("HiFi4" if r["fmt"] == "int8" else "LoFi")
        assert float(r["warm_s"]) >= 10 and abs(float(r["drift_pct"])) <= 2
        assert 0 < float(r["gemm_MHz"]) <= 1370 and 0 < float(r["whole_MHz"]) <= 1370
        assert 0 < gemm(r) <= peak(r) and 0 < perf(r) < peak(r)/int(r["products"])
        assert float(r["compose_ms"]) >= 0
        if r["series"] == "uniform" or r["bits"]:
            assert float(r["bits"]) >= 53 and r["bits"] == f"{-math.log2(float(r['rel_fro'])):.2f}"
        if r["scheme"] == "I":
            p = int(r["p"])
            assert int(r["products"]) == p*(p+1)//2
            assert int(r["radix"]) == 2*FORMATS[r["fmt"]][1]
        else:
            assert r["b"] == "54"
            moduli(r)
    for r in [main] + repeat:
        assert [r[k] for k in ("scheme", "fmt", "n", "s", "products", "bw", "shape", "bands")] == [
            "II", "bfp8", "14080", "14", "30", "20", "11x10", "1"]
        assert [r[k] for k in ("nout", "gemm_calls", "steps", "mid_fold", "fused_sq", "horner", "residue16")] == [
            "15", "240", "242", "6", "1", "7", "1"]
        assert r["moduli"] == "4096*,3721*,3481*,3249*,3025*,2809*,2209*,1849*,49S,41S,37S,31S,29S,23S"
        assert r["chash"] == main["chash"] and float(r["compose_ms"]) == 0
    narrow = data["II", "bfp2", 14080]
    assert [narrow[k] for k in ("s", "products", "horner", "nout", "gemm_calls")] == ["20", "329", "19", "24", "384"]
    for n, counts in ((3520, ("11", "32", "14")), (7040, ("14", "30", "14"))):
        assert tuple(data["II", "bfp8", n][k] for k in ("s", "products", "nout")) == counts
    assert all(data[s, fmt, 14080]["all_stable"] == "1" for s in ("I", "II")
               for fmt in ("bf16", "bfp8", "fp8", "int8"))
    assert max((r for r in uniform if r["n"] == "14080"), key=perf) == main
    return data, repeat


def values(data, repeat):
    m = data["II", "bfp8", 14080]
    t = phase_total(m)
    a = float(m["whole_ms"])
    g = float(m["gemm_ms"])
    clk = float(m["gemm_MHz"])
    bits = [float(r["bits"]) for r in data.values()]
    vals = dict(MinBits=f"{min(bits):.2f}", MaxBits=f"{max(bits):.2f}",
                MainPerf=f"{perf(m):.3f}", MainTime=f"{a:.3f}", MainBits=m["bits"],
                SmallPerf=f"{perf(data['II', 'bfp8', 3520]):.3f}",
                MidPerf=f"{perf(data['II', 'bfp8', 7040]):.3f}",
                SchemeRatio=f"{perf(m)/perf(data['I', 'bfp8', 14080]):.2f}",
                SplitTime=f"{float(m['slice_ms']):.1f}", GemmTime=f"{g:.1f}",
                ReconTime=f"{float(m['recon_ms']):.1f}", GemmTops=f"{gemm(m):.1f}",
                WholeClock=m["whole_MHz"], GemmClock=m["gemm_MHz"], ClockPct=f"{clk/13.5:.1f}",
                NominalPct=f"{100*gemm(m)/PEAK:.1f}", ObservedPct=f"{100*gemm(m)*1350/(PEAK*clk):.1f}",
                IdealPct=f"{100*perf(m)*30/PEAK:.1f}", GemmShare=f"{100*g/t:.1f}",
                TimeRatio=f"{t/a:.3f}", SumEquiv=f"{perf(m)*a/t:.2f}",
                GemmEquiv=f"{perf(m,'gemm_ms'):.2f}")
    bf = data["I", "bf16", 14080]
    bfp = data["I", "bfp8", 14080]
    assert bf["chash"] == bfp["chash"] and bf["shape"] == bfp["shape"] == "8x8"
    assert (bf["bw"], bfp["bw"]) == ("11", "22")
    i8, fp8 = (data["II", fmt, 14080] for fmt in ("int8", "fp8"))
    assert i8["products"] == "16" and fp8["products"] == "37" and float(fp8["compose_ms"]) > 0
    vals.update(FirstTops=f"{gemm(bfp):.1f}", FirstGemm=f"{float(bfp['gemm_ms']):.1f}",
                FirstOther=f"{phase_total(bfp)-float(bfp['gemm_ms']):.1f}",
                SecondOther=f"{t-g:.1f}", IntTops=f"{gemm(i8):.1f}", IntGemm=f"{float(i8['gemm_ms']):.1f}",
                FpTops=f"{gemm(fp8):.1f}", FpComp=f"{float(fp8['compose_ms']):.1f}")
    four = data["II", "bfp4", 14080]
    assert [four[k] for k in ("s", "products", "nout", "all_stable")] == ["17", "58", "33", "1"]
    assert moduli(four) == "4S+6Ka+7B2" and moduli(m) == "8S+6N"
    vals.update(BfpRatePct=f"{100*gemm(m)/gemm(four):.1f}",
                FourGemmTime=f"{float(four['gemm_ms']):.1f}",
                FourPerf=f"{perf(four):.3f}", BfpRatio=f"{perf(m)/perf(four):.2f}")
    for key, r in (("Bf", bf), ("Bfp", bfp)):
        vals[key + "Clock"] = r["gemm_MHz"]
        vals[key + "Util"] = f"{100*gemm(r)*1350/(PEAK*float(r['gemm_MHz'])):.1f}"
    for tag, r in zip(("A", "B", "C"), repeat):
        vals["Repeat" + tag] = f"{perf(r):.3f}"
    return "".join(r"\newcommand{\%s}{%s}" % pair + "\n" for pair in vals.items())


def tabular(rows):
    return "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)


def formats(data):
    rows = []
    for fmt, (name, d) in FORMATS.items():
        x, y = (data[s, fmt, 14080] for s in ("I", "II"))
        row = [name, d, x["radix"], x["p"]]
        for r in (x, y):
            rate = f"{perf(r):.3f}"
            if r == data["II", "bfp8", 14080]:
                rate = r"\textbf{" + rate + "}"
            row.extend([r["products"], r["bw"], f"{gemm(r):.1f}", f"{100*gemm(r)/peak(r):.0f}", rate])
            if r is x:
                row.append(moduli(y))
        rows.append(row)
    return r"\newcommand{\FormatRows}{%" + "\n" + tabular(rows) + "}\n"


def phi(rows):
    assert len(rows) == 20
    data = {(float(r["input"].split(":")[1]), r["scheme"], r["series"]): r for r in rows}
    result = []
    for v in (0.5, 1, 2, 4, 8):
        a, b, c, d = (data[v, s, mode] for s in ("I", "II") for mode in ("fixed", "auto"))
        for r in (a, b, c, d):
            assert (r["fmt"], r["n"]) == ("bfp8", "3520")
            assert r["bits"] == f"{-math.log2(float(r['rel_fro'])):.2f}"
        assert a["p"] == "10" and c["b"] == "54" and c["two_pass"] == "0"
        result.append([v, a["bits"], b["p"], b["bits"], c["bits"], d["b"], 1+int(d["two_pass"]), d["bits"]])
    assert all(float(row[k]) >= 53 for row in result for k in (3, 7))
    assert result[0][4] == "51.92"
    assert result[-1] == [8, "42.18", "13", "55.45", "37.91", "72", 2, "55.19"]
    return r"\newcommand{\PhiRows}{%" + "\n" + tabular(result) + "}\n"


def plot_data(data):
    scale = []
    for s, prefix in (("I", "oz1"), ("II", "oz2")):
        for fmt in FORMATS:
            scale.append("$" + prefix + "_" + fmt + " << EOD")
            for n in SIZES:
                value = perf(data[s, fmt, n])
                assert 0 < value < 9
                scale.append(f"{n} {value:.3f}")
            scale.append("EOD")
    bars = ["$ms << EOD"]
    for s in ("I", "II"):
        for fmt in ("bf16", "bfp8", "fp8", "int8"):
            r = data[s, fmt, 14080]
            assert phase_total(r) < 2300
            times = " ".join(f"{float(r[k + '_ms']):.1f}" for k in ("slice", "gemm", "compose", "recon"))
            bars.append(f"{s}-{fmt.upper()} {times} {phase_total(r):.0f}")
    bars.append("EOD")
    return {"ozscale": "\n".join(scale), "breakdown_ms": "\n".join(bars)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate table and plot inputs")
    args = parser.parse_args()
    data, repeat = validate(read("measurements.csv"))
    files = {HERE / "formats.tex": formats(data), HERE / "phi.tex": phi(read("exponent.csv")),
             HERE / "values.tex": values(data, repeat)}
    for name, block in plot_data(data).items():
        gp = FIG / f"fig_{name}.gp"
        before, after = gp.read_text(encoding="utf-8").split("# BEGIN DATA\n")
        _, after = after.split("\n# END DATA")
        files[gp] = before + "# BEGIN DATA\n" + block + "\n# END DATA" + after
    for dest, text in files.items():
        if args.write:
            dest.write_text(text, encoding="utf-8")
        elif dest.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Measurement mismatch in {dest}")
    m = data["II", "bfp8", 14080]
    print(f"48 uniform cases, 3 BFP8_b replicates, 20 exponent cases. "
          f"II-BFP8, N=14080: {m['whole_ms']} ms, {perf(m):.3f} TFLOPS, {m['bits']} bits.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("検査には assert が必要です．Python の最適化を無効にしてください．")
    main()

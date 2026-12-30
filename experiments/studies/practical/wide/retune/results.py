"""Rebuild the comparison from device telemetry, Dot2 and componentwise checks."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from collect import parse, read, record, usable
from device import GROUPS, N, TIME, UNIFORM, label, verify_log

TAGS = ("START,", "DOT2,", "CONFIG,", "TELEM,stage=whole,", "CHECKSUM,", "WHOLE-CHECK,",
        "OZ2_WIN:", "moduli:", "  recon pass ", "RECON-NSMALL,")


def extract(d, name):
    n, phi, seed, mode, width = name.split("-")
    text = verify_log(d / (name + ".log"), int(n), int(phi), int(seed), mode, int(width))
    assert text.endswith("COMPLETE\n") and "Test Passed" in text
    chk = (d / (name + ".checked")).read_text()
    assert chk.splitlines()[0] in text
    lines = [line for line in text.splitlines() if line.startswith(TAGS)]
    lines.append("DRIVER,seed=" + re.search(r" PRACTICAL_SEED=(\d+) ", text)[1])
    n = int(record(chk, "OPERANDS,")["n"])
    err = record(chk, "ERR,device=p150a,")
    i, j = int(err["i"]), int(err["j"])
    assert 0 <= i < n and 0 <= j < n
    with (d / (name + ".c")).open("rb") as f:
        f.seek(8*(i*n+j))
        value, = struct.unpack("<d", f.read(8))
    lines.append(f"PEAK,i={i},j={j},value={value.hex()}")
    return "\n".join(lines + chk.splitlines()[1:] + ["COMPLETE", ""])


def unpack(name, text, *, archived=False):
    n, phi, seed, mode, width = Path(name).name.split("-")
    scheme = "I" if mode in ("wide1", "base1") else "II"
    passes = 2 if scheme == "II" and int(phi) else 0
    kind = "steady" if seed == "7" and int(n) == N else "cold"
    key = Path(f"{n}-{seed}-{phi}-bfp8-{scheme}-{width}-{passes}-{kind}.log")
    r = parse(key, text, archived=archived)
    ref = record(text, "DOT2,")
    peak = record(text, "PEAK,")
    assert (peak["i"],peak["j"]) == (r["i"],r["j"])
    # Archived runs predate the CONFIG seed fix. Also check the actual argument.
    assert record(text, "DRIVER,")["seed"] == seed
    clock = ""
    if kind == "steady":
        t = record(text, "TELEM,stage=whole,")
        assert int(record(text, "START,")["temp_mC"]) <= 60000
        assert t["board_power_limit"] == "300" and t["miss"] == "0"
        clock = t["aiclk_mean"]
    if scheme == "I":
        assert int(r["products"]) == int(width)*(int(width)+1)//2
    elif phi == "8":
        assert "逆数の断片 5 本 + 5 本" in text
        assert "win_meas=1" in text
    r.update(driver=mode, log=name, dot_hi=ref["hi"], dot_lo=ref["lo"], aiclk_MHz=clock,
             peak_value=peak["value"],
             TFLOPS=f"{2*N**3 / 1e9 / float(r['whole_ms']):.6f}" if r["whole_ms"] else "",
             passed=int(usable(r)))
    return {k: str(v) for k, v in r.items()}


def audit(logs, *, archived=False):
    names = [label(n,phi,seed,m,b) for n,phi,seed,plans in GROUPS for m,b in plans]
    names += ["reverse/" + label(N,0,7,m,b) for m,b in reversed(UNIFORM)]
    assert set(logs) == set(names)
    rows = [unpack(name, logs[name], archived=archived) for name in names]
    old = read(HERE.parent / "results.csv")
    original = read(HERE.parents[1] / "results.csv")
    observed = read(HERE.parent / "trace/observed.csv")
    refs, moduli = {}, {}
    for r in rows:
        m, w, phi, s = (r[k] for k in ("driver", "width", "phi", "seed"))
        ref = tuple(r[k] for k in ("ahash", "bhash", "cpu_hash", "cpu_rel", "dot_hi", "dot_lo"))
        assert refs.setdefault((r["n"],phi,s),ref) == ref
        if phi == "0":
            base, = [z for z in original if z["n"] == r["n"] and z["phi"] == "0" and z["fmt"] == "bfp8"
                     and z["scheme"] == r["scheme"] and z["width"] == w and z["seed"] == s]
            assert r["passed"] == "1"
        else:
            base, = [z for z in old if z["n"] == r["n"] and z["seed"] == s and z["driver"] == "norm"
                     and (r["n"] != "3520" or z["mode"] == "cold")]
            if r["scheme"] == "II":
                mods = re.search(r" m=\{(.*?)\}", logs[r["log"]])[1]
                assert len(mods.split(",")) == int(r["moduli"])
                assert moduli.setdefault((r["n"],s,w),mods) == mods
                if s == "7" and int(r["n"]) == N:
                    expected, = [z for z in old if z["n"] == r["n"] and z["seed"] == s
                                 and z["driver"] == "six5" and z["width"] == w]
                    assert r["products"] == expected["products"]
            if s == "7" and int(r["n"]) == N and m in ("raised", "wide1") and w != "20":
                key = ("boost" if m == "wide1" else m) + "-" + w
                matches = [z for z in observed if z["run"] == key]
                assert {r["chash"]} == {z["chash"] for z in matches}
                assert any(z["i"] == r["i"] and z["j"] == r["j"] and
                           float.fromhex(z["out"]) == float.fromhex(r["peak_value"]) for z in matches)
        for k in ("ahash", "bhash", "cpu_hash"):
            assert base[k] == r[k]
        if phi == "0" or (m == "norm" and w == "120"):
            for k in ("chash", "violations", "products", "worst"):
                assert base[k] == r[k], (r["log"], k, base[k], r[k])
    for x in read(HERE / "fallback.csv"):
        r, = [row for row in rows if all(row[k] == x[k] for k in ("n","seed","driver","ahash","bhash"))
              and row["width"] == x["requested_b"]]
        assert x["actual_b"] != r["width"] and r["chash"] != x["chash"]
    return rows


def manuscript(rows):
    # All six large inputs must pass both tests. The performance column
    # uses only the three timed repetitions on seed 7, never the cold runs.
    lines = [r"\newcommand{\RetuneRows}{%"]
    eligible, bits, maxima = [], set(), {}
    for mode, width in sorted(TIME, key=lambda x: (x[1], x[0] == "norm")):
        data = [r for r in rows if r["driver"] == mode and int(r["width"]) == width
                and int(r["n"]) == N and r["phi"] == "8"]
        assert sorted(int(x["seed"]) for x in data) == [7,30,31,32,33,34]
        r, = [x for x in data if x["seed"] == "7"]
        bits.add(f"{float(r['bits']):.2f}")
        passed = sum(int(x["passed"]) for x in data)
        param = "p" if mode == "wide1" else "b"
        star = "$^{*}$" if mode == "norm" else ""
        name = f"{r['scheme']}{star}, $"+param+f"={width}$"
        lines.append(" & ".join([name, r["products"], f"{float(r['TFLOPS']):.3f}",
                                r["violations"], f"{float(r['worst']):.3g}", str(passed)]) + r" \\")
        maxima[mode, width] = max(float(x["worst"]) for x in data)
        if r["scheme"] == "II" and passed == 6:
            eligible.append((int(r["products"]), maxima[mode, width], mode, r))
    lines.append("}")
    # Select by work and worst componentwise error, never by small timing
    # differences between kernels computing the same number of products.
    _, _, _, best = min(eligible)
    (precision,) = bits
    mark = "^{*}" if best["driver"] == "norm" else ""
    small = {s: {r["seed"] for r in rows if r["n"] == "3520" and r["scheme"] == s and r["passed"] == "1"}
             for s in ("I", "II")}
    lines.extend([r"\newcommand{\RetuneSmallBoth}{%d}" % len(small["I"] & small["II"]),
                  r"\newcommand{\RetuneWidth}{%s%s}" % (best["width"], mark),
                  r"\newcommand{\RetuneBits}{%s}" % precision,
                  r"\newcommand{\RetuneTwentyWorst}{%.3g}" % maxima["wide1", 20],
                  r"\newcommand{\RetuneRaisedWorst}{%.3f}" % maxima["raised", 120],
                  r"\newcommand{\RetuneNormWorst}{%.3f}" % maxima["norm", 120],
                  r"\newcommand{\RetuneSeconds}{%.3f}" % (float(best["whole_ms"])/1000),
                  r"\newcommand{\RetuneSpeed}{%.3f}" % float(best["TFLOPS"])])
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = HERE / "logs.json.gz"
    if args.from_dir:
        logs = {label(n,p,s,m,b): extract(args.from_dir, label(n,p,s,m,b))
                for n,p,s,plans in GROUPS for m,b in plans}
        for m,b in reversed(UNIFORM):
            key = label(N,0,7,m,b)
            logs["reverse/" + key] = extract(args.from_dir / "reverse", key)
    else:
        logs = json.loads(gzip.decompress(path.read_bytes()))
    rows = audit(logs, archived=args.from_dir is None)
    tex = manuscript(rows)
    if args.write:
        if args.from_dir:
            path.write_bytes(gzip.compress(json.dumps(logs, ensure_ascii=False, sort_keys=True).encode(), mtime=0))
        with (HERE / "results.csv").open("w") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
        (HERE / "values.tex").write_text(tex)
    assert (HERE / "values.tex").read_text() == tex
    assert read(HERE / "results.csv") == rows
    for r in rows:
        print(r["log"], r["TFLOPS"], r["violations"], f"{float(r['worst']):.6g}", r["passed"])
    print("Verified", len(rows), "full-output runs")


if __name__ == "__main__":
    main()

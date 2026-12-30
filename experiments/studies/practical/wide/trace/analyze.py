# SPDX-License-Identifier: Apache-2.0
"""Signed error budgets for the saved p150a observations, in units of gamma_n |A||B|."""

import csv
import gzip
import json
import math
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 14080
H = 256  # Common scale for individual FP64 values; checked on every conversion.
ONE = 1 << (2 * H)
FOCUS = (4604, 9065)


def observations():
    with (HERE / "observed.csv").open() as f:
        rows = list(csv.DictReader(f))
    runs = {}
    for row in rows:
        point = int(row["i"]), int(row["j"])
        group = runs.setdefault(row["run"], {})
        assert point not in group
        group[point] = row
    with (HERE.parent / "results.csv").open() as f:
        published = {r["driver"] + "-" + r["width"]: r for r in csv.DictReader(f)
                     if r["n"] == str(N) and r["seed"] == "7"}
    assert set(runs) == {"extended-19", "extended-21", "boost-19", "boost-21",
                         "six5-112", "six5-120", "zero-112", "zero-120",
                         "raised-112", "raised-120", "twosum-120", "fine-120", "norm-120"}
    for name, group in runs.items():
        count = sum(abs(float(r["ratio"])) > 1 for r in group.values())
        assert all(int(r["violations"]) == count for r in group.values())
        assert len({r["chash"] for r in group.values()}) == 1
        if name in published:
            old = published[name]
            assert old["chash"] == group[FOCUS]["chash"] and int(old["violations"]) == count
            assert float(old["worst"]) == max(abs(float(r["ratio"])) for r in group.values())
        if name.startswith(("extended-", "boost-")):
            assert group.keys() == runs["extended-19"].keys()
    with gzip.open(HERE.parent / "logs.json.gz", "rt") as f:
        logs = json.load(f)
    mods = {}
    for b in (112, 120):
        ref = runs[f"six5-{b}"][FOCUS]
        assert runs[f"zero-{b}"][FOCUS] == dict(ref, run=f"zero-{b}")
        log = logs[published[f"six5-{b}"]["log"]]
        mods[b] = list(map(int, re.findall(r"\d+", re.search(r"m=\{(.*?)\}", log)[1])))
    return runs, mods


def held_out():
    """The same element is worst for all seven configurations on seed 34."""
    path = HERE.parent / "retune"
    with gzip.open(path / "logs.json.gz", "rt") as f:
        logs = json.load(f)
    runs, mods = {}, {}
    with (path / "results.csv").open() as f:
        for r in csv.DictReader(f):
            if r["n"] != str(N) or r["seed"] != "34":
                continue
            point = int(r["i"]), int(r["j"])
            assert point == (8358, 11886)
            runs[r["driver"] + "-" + r["width"]] = {point: dict(r, out=r["peak_value"])}
            if r["scheme"] == "II":
                ms = list(map(int, re.findall(r"\d+", re.search(r"m=\{(.*?)\}", logs[r["log"]])[1])))
                assert mods.setdefault(int(r["width"]), ms) == ms
    assert len(runs) == 7
    return runs, mods


def scaled(word):
    x = math.ldexp(float.fromhex(word), H)
    assert x.is_integer()
    return int(x)


def operands(stream, ea, eb, b):
    for _ in range(N):
        pair = []
        for e in (ea, eb):
            x, h, m, l, *digits = next(stream).split()
            w = sum(map(scaled, (h, m, l))) << (e - (b - 100 if b > 0 else 0))
            pair.append((scaled(x), w, tuple(map(int, digits))))
        yield pair


def fold(digits, bits):
    z = 0
    for x in digits:
        z = (z << bits) + x
    return z


def products(pairs, p, e):
    # Full product of the p-digit operands vs. the retained triangle i+j < p.
    full = tri = 0
    for (_, _, a), (_, _, b) in pairs:
        prefix = [0]
        for digit in b[:p]:
            prefix.append((prefix[-1] << 6) + digit)
        full += fold(a[:p], 6) * prefix[p]
        tri += sum(x * prefix[p-j] for j, x in enumerate(a[:p]) if x)
    return full << (2*H + e - 12*p), tri << (2*H + e - 6*(p+1))


def center(x):
    return x - round(x)


def binary(word):
    return F(float.fromhex(word))


def crt(d, mode, b, e, q, mods, preserve=False):
    """Measure errors with respect to the exact integer residues. Undo scaling before summing."""
    shift = 32 if mode in ("norm", "raised") else 0
    args = [b, e, shift, int(preserve)]
    for m in mods:
        args.extend([m, (q + m//2) % m - m//2])
    data = subprocess.check_output([d / ("crt-" + mode), *map(str, args)], text=True)
    product = math.prod(mods)
    assert 2*abs(q) < product
    unit = product * F(2)**(e - 2*b)
    old = [F(0)] * 3
    coeff = mul = add = F(0)
    lost = {}
    for line in data.splitlines():
        t = line.split()
        if t[0] == "C":
            fixed = center(F(int(t[1], 16), 1 << 124))
            out = binary(t[2])
            break
        p, m = map(int, t[1:3])
        scale = F(2)**(-shift if p == 2 else 0)
        new = sum(map(binary, t[-3:])) * scale
        if t[0] == "F":
            k = int(t[4])
            f, actual = map(binary, t[5:7])
            coeff += k*f*scale
            diff = (actual - k*f)*scale
            if p == 1:
                assert diff == 0 and new == old[p] + actual
            mul += diff
            add += new - old[p] - actual*scale
            if k*f and not actual:
                assert p == 2 and t[3] == "5" and abs(f) < F(2)**-126
                lost[m] = diff*unit
        else:
            # Dropping an integer is intentional, any non-integer change is an error.
            if p == 1:
                assert center(new - old[p]) == 0
            add += center((new - old[p])/scale)*scale
        old[p] = new
    errors = [center(coeff - F(q, product))*unit, mul*unit, add*unit,
              center(fixed - sum(old))*unit, out - fixed*unit]
    assert sum(errors) == out - q*F(2)**(e - 2*b)
    return out, errors, lost


def check(r, out, ref, bound):
    assert binary(r["out"]) == out
    ratio = float((out-ref)/bound)
    if "ratio" in r:
        assert math.isclose(ratio, float(r["ratio"]), rel_tol=1e-9, abs_tol=1e-10)
    else:
        assert math.isclose(abs(ratio), float(r["worst"]), rel_tol=1e-9, abs_tol=1e-10)


def analyze(d, runs, mods, stream):
    for line in stream:
        i, j, b, ea, eb = map(int, line.split())
        pairs = list(operands(stream, ea, eb, b))
        ref = sum(x[0]*y[0] for x, y in pairs)
        bound = F(N * sum(abs(x[0]*y[0]) for x, y in pairs), 2**53-N)
        load = sum(x[1]*y[1] for x, y in pairs)
        e = ea + eb
        if b <= 0:
            mode = "wide1" if "wide1-19" in runs else ("extended" if b == 0 else "boost")
            diff = [x[1]*y[1] - x[0]*y[0] for x, y in pairs]
            k = max(range(N), key=lambda k: abs(diff[k]))
            if abs(load-ref) > bound:
                a, y = pairs[k]
                ey = abs(y[0]).bit_length() - 1 - H - eb
                print("  input", i, j, "k", k, "a", a[0]/2**H, "b", y[0]/2**H,
                      "normalized B exponent", ey, "B change", (y[1]-y[0])/2**H)
            for p in (19, 20, 21):
                name = f"{mode}-{p}"
                if name not in runs:
                    continue
                full, tri = products(pairs, p, e)
                out = F(float(F(tri, ONE)))
                check(runs[name][i,j], out, F(ref, ONE), bound/ONE)
                parts = [load-ref, full-load, tri-full, out*ONE-tri, out*ONE-ref]
                print(name, i, j, "load digits triangle rounding total",
                      *(f"{float(x/bound):+.9g}" for x in parts),
                      "largest load term", k, f"{float(diff[k]/bound):+.9g}")
        else:
            q = sum(fold(x[2], 20)*fold(y[2], 20) for x,y in pairs)
            quant = q << (2*H + e - 2*b)
            for name, group in runs.items():
                mode, width = name.split("-")
                if int(width) != b or (i,j) not in group:
                    continue
                out, errors, lost = crt(d, mode, b, e, q, mods[b])
                check(group[i,j], out, F(ref, ONE), bound/ONE)
                parts = [quant-ref, *(x*ONE for x in errors), out*ONE-ref]
                print(name, i, j, "input coeff mul add fixed pack total",
                      *(f"{float(x/bound):+.9g}" for x in parts))
                if lost:
                    print("  lost terms", *(f"m={m} {float(x*ONE/bound):+.9g}" for m,x in lost.items()))
                if mode == "six5":
                    alt, _, _ = crt(d, mode, b, e, q, mods[b], preserve=True)
                    assert alt == binary(runs[f"raised-{b}"][i,j]["out"])


def replay(d, seed, runs, mods):
    print("seed", seed)
    points = set()
    for run, group in runs.items():
        mode, width = run.split("-")
        b = {"extended": 0, "boost": -22, "wide1": -22}.get(mode, int(width))
        points.update((i,j,b) for i,j in group)
    with (d / "points.in").open("w") as f:
        for point in sorted(points):
            print(*point, file=f)
    with (d / "points.txt").open("w") as f:
        subprocess.run(["bash", d / "host.sh", "env", "OZ_PHI=8", "bash", "-c",
                        f"cd /trial && ./split {seed} < points.in"], stdout=f, check=True)
    with (d / "points.txt").open() as f:
        analyze(d, runs, mods, f)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), 7, *observations())
    replay(Path(sys.argv[1]), 34, *held_out())

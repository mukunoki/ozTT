"""Reproduce the BFP8_b exponent-spread experiment and audit full-output records."""

import argparse
import csv
import gzip
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

if __package__:
    from .collect import HERE, parse, read, usable
    from .measure import measure
    from .evidence import check_build
else:
    from collect import HERE, parse, read, usable
    from measure import measure
    from evidence import check_build

RESULTS = HERE / "wide"
SEEDS = (7, 23, 24, 25, 26, 27, 28, 29)
LARGE_HELDOUT = (30, 31, 32, 33, 34)
CONTROLS = (("six", 100), ("six5", 100), ("six", 112), ("six5", 112), ("six5", 110), ("six5", 108))
TAGS = (
    "CONFIG,",
    "CHECKSUM,",
    "TELEM,stage=whole,",
    "WHOLE-CHECK,",
    "OPERANDS,",
    "ERR,",
    "  recon pass ",
    "OZ2_WIN:",
    "moduli:",
)


def runs():
    for seed in SEEDS[:3]:
        yield "extended", 19, seed, 3520, True
    for driver, width in CONTROLS:
        yield driver, width, 7, 3520, False
    for seed in SEEDS:
        yield "six5", 112, seed, 3520, seed in SEEDS[:3]
    for seed in SEEDS[3:]:
        yield "extended", 19, seed, 3520, False
    yield "extended", 19, 7, 14080, True
    yield "six5", 112, 7, 14080, True
    yield "six5", 120, 7, 14080, True
    yield "extended", 21, 7, 14080, True
    yield "norm", 120, 7, 14080, True
    for seed in SEEDS:
        yield "norm", 120, seed, 3520, False
    yield "norm", 120, 7, 3520, True
    # Accuracy only. The five timed rows in Table V all use seed 7.
    for seed in LARGE_HELDOUT:
        yield "norm", 120, seed, 14080, False
    for driver in ("grid", "shift", "twosum", "fine"):
        yield driver, 120, 7, 14080, False


def label(driver, width, seed, n, timing):
    prefix = "" if driver == "extended" else f"trials-{driver}/"
    scheme, passes = ("I", 0) if driver == "extended" else ("II", 2)
    return f"{prefix}{n}-{seed}-8-bfp8-{scheme}-{width}-{passes}-{'steady' if timing else 'cold'}.log"


def run(d):
    if d.is_absolute() or not d.resolve().is_relative_to(Path("generated").resolve()):
        raise ValueError("use a relative path under generated")
    check_build()
    for case in runs():
        driver, width, seed, n, timing = case
        f = d / label(*case)
        if f.parent != d:
            f.parent.mkdir(exist_ok=True)
            for name in ("host.sh", "check"):
                shutil.copy2(d / name, f.parent / name)
        scheme = "I" if driver == "extended" else "II"
        measure(
            f.parent,
            "bfp8",
            scheme,
            width,
            seed,
            8,
            n,
            0 if scheme == "I" else 2,
            timing,
            driver=d / f"{driver}_bfp8",
        )
        parse(f)
    check_build()


def extract(d):
    logs = {}
    for case in runs():
        key = label(*case)
        text = (d / key).read_text()
        if not text.endswith("COMPLETE\n"):
            raise ValueError(f"Incomplete run {key}")
        logs[key] = "".join(s + "\n" for s in text.splitlines() if s.startswith(TAGS)) + "COMPLETE\n"
    return logs


def rows(logs, check_grid=None, *, archived=False):
    if set(logs) != {label(*r) for r in runs()}:
        raise ValueError("wrong run matrix")
    inputs = {}
    moduli = {}
    tested = set()
    for case in runs():
        driver, width, seed, n, timing = case
        k = label(*case)
        raw = logs[k]
        r = parse(Path(k), raw, archived=archived)
        if driver != "extended":
            nfrag = 3 if driver == "six" else 5
            assert f"逆数の断片 5 本 + {nfrag} 本" in raw
            assert "OZ2_WIN:" in raw and "win_meas=1" in raw
            prefix = f"s={r['moduli']} b={width}  m="
            (line,) = [x for x in raw.splitlines() if x.startswith("moduli:")]
            assert prefix in line
            chosen = line.split(prefix)[1].split("}")[0].removeprefix("{")
            assert len(chosen.split(",")) == int(r["moduli"])
            assert moduli.setdefault((n, seed, width), chosen) == chosen
            if check_grid and driver == "norm" and chosen not in tested:
                values = re.findall(r"\d+", chosen)
                assert len(values) == int(r["moduli"])
                subprocess.run(
                    ["bash", str(check_grid / "host.sh"), "/trial/check_grid", str(width), *values],
                    check=True,
                )
                tested.add(chosen)
        else:
            nfrag = ""
            assert int(r["products"]) == width * (width + 1) // 2
        pair = tuple(r[a] for a in ("ahash", "bhash", "cpu_hash", "cpu_rel"))
        assert inputs.setdefault((n, seed), pair) == pair
        r.update(
            log=k,
            driver=driver,
            grid_bits=("" if driver == "extended" else 68 if driver in ("grid", "shift", "fine", "norm") else 64),
            second_pass_fragments=nfrag,
            TFLOPS=f"{2 * n**3 / 1e9 / float(r['whole_ms']):.6f}" if timing else "",
        )
        yield {key: str(value) for key, value in r.items()}


def audit(records):
    baseline = read(HERE / "results.csv")

    def item(s, driver, width, timed):
        (r,) = (
            r
            for r in records
            if r["n"] == "3520"
            and r["driver"] == driver
            and r["seed"] == str(s)
            and r["width"] == str(width)
            and bool(r["whole_ms"]) == timed
        )
        return r

    for driver, scheme, width, mode in [("extended", "I", "19", "scaled"), ("six", "II", "100", "cold")]:
        for seed in SEEDS[:3] if driver == "extended" else (7,):
            (base,) = (
                r
                for r in baseline
                if r["phi"] == "8"
                and r["width"] == width
                and r["scheme"] == scheme
                and r["seed"] == str(seed)
                and r["mode"] == mode
            )
            current = item(seed, driver, width, driver == "extended")
            assert all(
                base[k] == current[k]
                for k in ["ahash", "bhash", "chash", "cpu_hash", "violations", "worst"]
            )
    for driver, width, count in [("six", 100, 16), ("six5", 100, 16), ("six", 112, 8), ("six5", 112, 0)]:
        assert int(item(7, driver, width, False)["violations"]) == count
    assert item(7, "six5", 112, True)["chash"] == item(7, "six5", 112, False)["chash"]
    for seed in SEEDS:
        for driver, width in [("six5", 112), ("extended", 19)]:
            r = item(seed, driver, width, seed in SEEDS[:3])
            assert usable(r) and int(r["products"]) == (67 if driver == "six5" else 190)
    large = {(r["driver"], int(r["width"])): r for r in records
             if r["n"] == "14080" and r["mode"] == "steady"}
    for k, count in [(("extended", 19), 10), (("extended", 21), 3), (("six5", 112), 1), (("six5", 120), 1)]:
        r = large[k]
        assert (r["i"], r["j"]) == ("4604", "9065")
        assert int(r["violations"]) == count
        assert float(r["bits"]) > 53
    final = large["norm", 120]
    assert usable(final) and int(final["products"]) == 71
    assert final["products"] == large["six5", 120]["products"]
    assert float(final["worst"]) < 0.01
    # rows() already checks operand hashes and the complete list of moduli
    # between variants at the same (n, seed, width).
    extra = [r for r in records if r["n"] == "14080" and r["mode"] == "cold"]
    controls = [r for r in extra if r["seed"] == "7"]
    grid, shift, twosum, fine = controls
    assert [r["driver"] for r in controls] == ["grid", "shift", "twosum", "fine"]
    base = large["six5", 120]
    assert all(twosum[k] == base[k] for k in ("grid_bits", "violations", "worst", "i", "j", "quad"))
    assert twosum["chash"] != base["chash"]
    assert usable(fine) and float(final["worst"]) < float(fine["worst"]) < 1
    # Coordinates and bound of the entry traced in wide/replay.cpp.
    for r in (grid, shift):
        assert (r["i"], r["j"]) == ("7690", "9394")
        assert abs(float(r["quad"]) - 294933457.0885361) < 0.0001
    assert all((r["moduli"], r["products"]) == ("23", "71") for r in controls)
    other = [r for r in extra if r["driver"] == "norm"]
    assert tuple(int(r["seed"]) for r in other) == LARGE_HELDOUT
    assert len({(r["ahash"], r["bhash"]) for r in [final, *other]}) == 1 + len(other)
    assert all(usable(r) for r in other)
    assert all(usable(item(seed, "norm", 120, False)) for seed in SEEDS)
    assert item(7, "norm", 120, True)["chash"] == item(7, "norm", 120, False)["chash"]


def report(records):
    print("n seed scheme driver width products ms TFLOPS bits violations maximum-ratio")
    for r in records:
        if r["mode"] == "steady" or int(r["seed"]) >= 25 or r["n"] == "14080":
            print(
                r["n"],
                r["seed"],
                r["scheme"],
                r["driver"],
                r["width"],
                r["products"],
                r["whole_ms"],
                r["TFLOPS"],
                r["bits"],
                r["violations"],
                f"{float(r['worst']):.5g}",
            )


def verify(d=RESULTS, *, check_grid=None, write=False):
    """Rebuild the tabulated output from the actual device and reference logs."""
    logs = json.loads(gzip.decompress((d / "logs.json.gz").read_bytes()))
    records = list(rows(logs, check_grid, archived=not write and d.resolve() == RESULTS))
    audit(records)
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    if write:
        (d / "results.csv").write_text(text.getvalue())
    if (d / "results.csv").read_text() != text.getvalue():
        raise ValueError("stale wide-input results")
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, help="measure in a prepared directory under generated/")
    cli.add_argument("--pack", type=Path, help="extract a complete run into DIR/records")
    cli.add_argument("--check-grid", type=Path, help="run first-pass tests with DIR/check_grid")
    cli.add_argument(
        "--verify", type=Path, default=RESULTS, help="directory containing logs.json.gz and results.csv"
    )
    args = cli.parse_args()
    if args.run:
        run(args.run)
    d = args.verify
    if args.pack or args.run:
        src = args.pack or args.run
        d = src / "records"
        d.mkdir(exist_ok=True)
        raw = json.dumps(extract(src), sort_keys=True, separators=(",", ":")).encode()
        (d / "logs.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    rows_out = verify(d, check_grid=args.check_grid or args.run, write=bool(args.pack or args.run))
    report(rows_out)
    print(f"Verified {len(rows_out)} runs in {d}")


if __name__ == "__main__":
    main()

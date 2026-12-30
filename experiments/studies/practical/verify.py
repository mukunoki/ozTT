"""Rebuild the practical accuracy results from the archived measurement records."""

import argparse
import gzip
import json
from pathlib import Path

if __package__:
    from .collect import HERE, choose, parse, read, usable
else:
    from collect import HERE, choose, parse, read, usable


def verify(d=HERE):
    logs = json.loads(gzip.decompress((d / "logs.json.gz").read_bytes()))
    rows = read(d / "results.csv")
    assert len(rows) == 115 and len(logs) == len(rows)
    assert [
        {k: str(v) for k, v in parse(Path(name), logs[name], archived=d.resolve() == HERE).items()}
        for name in sorted(logs)
    ] == rows
    plan = {(r["fmt"], r["scheme"]): r["width"] for r in choose(rows)}
    hold = [r for r in rows if r["seed"] == "23" and r["phi"] == "0"]
    assert len(hold) == 16 and all(map(usable, hold))
    assert plan == {(r["fmt"], r["scheme"]): r["width"] for r in hold}
    assert [plan["bfp8", s] for s in ["I", "II"]] == ["9", "52"]
    inputs = {}
    for r in rows:
        key = tuple(r[k] for k in ("n", "seed", "phi"))
        pair = r["ahash"], r["bhash"], r["cpu_hash"]
        assert inputs.setdefault(key, pair) == pair
    for a in read(HERE / "inputs.csv"):
        if a["n"] != "7040":
            assert inputs[a["n"], a["seed"], a["phi"]][:2] == (a["ahash"], a["bhash"])
    wide = {
        (r["seed"], r["phi"], r["scheme"], r["width"], r["mode"]): r for r in rows if r["phi"] != "0"
    }
    for r in read(HERE.parent / "exponent.csv"):
        if (
            r["series"] == "auto"
            and r["n"] == "3520"
            and r["input"] in ("phi:4", "phi:8")
            and r["fmt"] == "bfp8"
        ):
            assert (
                wide["7", r["input"][-1], r["scheme"], r["p"] or r["b"], "cold"]["chash"] == r["chash"]
            )
    for w in ("13", "17"):
        assert wide["7", "8", "I", w, "cold"]["chash"] == wide["7", "8", "I", w, "scaled"]["chash"]
    for s, w, c in [("I", "13", "1045709"), ("II", "72", "1176440")]:
        r = wide["7", "8", s, w, "cold"]
        assert float(r["bits"]) >= 55 and r["violations"] == c
    for seed, count in [("7", "16"), ("23", "6"), ("24", "2")]:
        assert usable(wide[seed, "8", "I", "19", "scaled"])
        assert wide[seed, "8", "II", "100", "cold"]["violations"] == count
        for phi, p, b in [("2", "11", "59"), ("4", "14", "73")]:
            assert usable(wide[seed, phi, "I", p, "cold"]) and usable(wide[seed, phi, "II", b, "cold"])
    timed = {r["scheme"]: r for r in rows if r["mode"] == "steady"}
    assert len(timed) == 2 and all(
        usable(r) and r["n"] == "14080" and r["width"] == plan["bfp8", s] for s, r in timed.items()
    )
    ref = {
        r["scheme"]: r
        for r in read(HERE.parent / "measurements.csv")
        if r["series"] == "uniform" and r["n"] == "14080" and r["fmt"] == "bfp8"
    }
    high = [r for r in rows if r["n"] == "14080" and r["mode"] == "cold"]
    assert len(high) == 2 and all(usable(r) and r["chash"] == ref[r["scheme"]]["chash"] for r in high)
    for r in [*timed.values(), *high]:
        assert float(r["worst"]) < 8e-6 and float(r["cpu_worst"]) < 4.1e-5
    assert wide["7", "8", "I", "13", "cold"]["products"] == "91"
    assert wide["7", "8", "I", "19", "scaled"]["products"] == "190"
    return timed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE)
    verify(parser.parse_args().directory)
    print("115 runs verified, including 16 held-out uniform cases and four complete 14080 outputs.")

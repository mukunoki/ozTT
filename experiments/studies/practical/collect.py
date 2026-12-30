"""Extract accepted runs from a measurement directory."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from .evidence import check_config, record
    from .measure import FORMATS, candidates
else:
    from evidence import check_config, record
    from measure import FORMATS, candidates

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def parse(path, raw=None, *, archived=False):
    text = path.read_text() if raw is None else raw
    n, seed, phi, fmt, scheme, w, passes, mode = path.stem.split("-")
    if mode not in ("cold", "steady", "scaled") or not text.endswith("COMPLETE\n"):
        raise ValueError(path)
    cfg = check_config(text, seed=seed, phi=phi, scheme=scheme, width=w, timing=mode == "steady",
                       fmt=fmt, passes=passes, archived=archived)
    op = record(text, "OPERANDS,")
    dev = record(text, "ERR,device=p150a,")
    cpu = record(text, "ERR,device=OpenBLAS,")
    check = record(text, "CHECKSUM,")
    assert check["chash"] == cfg["chash"] == dev["chash"]
    assert math.isclose(float(check["rel_fro"]), float(dev["fro"]), rel_tol=1e-10)
    assert op["seed"] == seed and op["n"] == n
    for row in (dev, cpu):
        assert int(row["total"]) == int(n) ** 2 and int(row["zeros"]) == 0
        assert math.isclose(float(row["gamma"]), int(n) / (2**53 - int(n)))
        assert abs(float(row["bits"]) + math.log2(float(row["fro"]))) < 1e-8
        assert math.isclose(float(row["worst"]), float(row["quad"]), rel_tol=1e-6)
        assert 0 <= int(row["count"]) <= int(n) ** 2
        assert (float(row["worst"]) > 1) == (int(row["count"]) > 0)
    assert int(cpu["count"]) == 0
    ms = warm = drift = ""
    if mode == "steady":
        t = record(text, "TELEM,stage=whole,")
        check = record(text, "WHOLE-CHECK,")
        assert all(check[k] == "1" for k in ["identical", "filled", "sentinel", "post_timing", "counts"])
        warm, drift = t["warm_s"], t["drift_pct"]
        assert float(warm) >= 10 and abs(float(drift)) < 2 and t["iters"] == "3" and t["capped"] == "0"
        ms = cfg["whole_ms"]
        assert math.isclose(float(t["timed_s"]) * 1000 / 3, float(ms), abs_tol=0.02)
    return {
        "n": n,
        "seed": seed,
        "phi": phi,
        "fmt": fmt,
        "scheme": scheme,
        "width": w,
        "mode": mode,
        "products": cfg["npairs" if scheme == "I" else "ngemm"],
        "moduli": cfg.get("s", ""),
        "passes": 1 + int(cfg["two_pass"]) if scheme == "II" else "",
        "ahash": op["ahash"],
        "bhash": op["bhash"],
        "chash": dev["chash"],
        "rel": dev["fro"],
        "bits": dev["bits"],
        "worst": dev["worst"],
        "violations": dev["count"],
        "i": dev["i"],
        "j": dev["j"],
        "quad": dev["quad"],
        "cpu_hash": cpu["chash"],
        "cpu_rel": cpu["fro"],
        "cpu_worst": cpu["worst"],
        "cpu_violations": cpu["count"],
        "whole_ms": ms,
        "warm_s": warm,
        "drift_pct": drift,
        "log": path.name,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def usable(r):
    return int(r["violations"]) == 0 and float(r["rel"]) <= max(2**-53, float(r["cpu_rel"]))


def choose(rows):
    pool = [r for r in rows if (r["n"], r["seed"], r["phi"], r["mode"]) == ("3520", "7", "0", "cold")]
    assert sorted((r["fmt"], r["scheme"], int(r["width"])) for r in pool) == sorted(candidates())
    for fmt in FORMATS:
        for s in ("I", "II"):
            fits = [r for r in pool if r["fmt"] == fmt and r["scheme"] == s and usable(r)]
            yield min(fits, key=lambda r: (int(r["products"]), float(r["rel"]), int(r["width"])))


def collect(d):
    # Retain only the machine-readable evidence used by the parser.
    logs = {}
    for folder in [d, *(f for f in d.iterdir() if f.is_dir())]:
        for f in folder.glob("[0-9]*-*-*-*-*-*-*-*.log"):
            source = f.read_text()
            if f.name in logs or not source.endswith("COMPLETE\n"):
                raise ValueError(f)
            logs[f.name] = (
                "".join(
                    s + "\n"
                    for s in source.splitlines()
                    if s.startswith(
                        (
                            "CONFIG,",
                            "CHECKSUM,",
                            "TELEM,stage=whole,",
                            "WHOLE-CHECK,",
                            "OPERANDS,",
                            "ERR,",
                        )
                    )
                )
                + "COMPLETE\n"
            )
    if not logs:
        raise ValueError(f"no completed runs in {d}")
    raw = json.dumps(logs, sort_keys=True, separators=(",", ":")).encode()
    rows = [parse(Path(name), logs[name]) for name in sorted(logs)]
    (d / "logs.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    d = args.directory
    if args.plan:
        rows = [parse(f) for f in d.glob("3520-7-0-*-cold.log")]
        plans = "".join("{fmt} {scheme} {width}\n".format(**r) for r in choose(rows))
        (d / "plans.txt").write_text(plans)
        print(plans)
    else:
        rows = collect(d)
        with (d / "results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(len(rows), "runs checked")

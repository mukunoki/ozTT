"""Recover and validate the paired single-product and five-product experiments."""

import csv
import re
import sys
from argparse import ArgumentParser
from hashlib import sha256
from io import StringIO
from math import isfinite, log2
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from collect import fields, unique
from lib.oz_logs import timing_reasons

CASES = ("4", "8", "power")
POLICIES = ("each", "first", "cpu")


def items(raw, tag):
    return [fields(line) for line in raw.splitlines() if line.startswith(tag + ",")]


def cpu_check(raw):
    device = unique(raw, "DEVICE")
    assert all(s in device for s in ("threads=8", "SkylakeX", "0.3.20"))


def hashes(raw):
    r = fields(unique(raw, "OPERANDS"))
    assert r["n"] == "14080" and r["case"] == "random"
    return {"ahash": r["ahash"], "bhash": r["bhash"]}


def collect(log):
    files = {}

    def get(name):
        data = (log / name).read_bytes()
        files[name] = sha256(data).hexdigest()
        return data.decode()

    large, batch, accuracy = [], [], []
    for scheme, param in [("I", "p"), ("II", "b")]:
        stem = "large-" + scheme
        file = (log / (stem + ".ok")).read_text().strip()
        assert re.fullmatch(stem + "-[123].log", file)
        raw, plan = get(file), get("plan-" + scheme + ".log")
        assert hashes(raw) == hashes(plan)
        assert int(re.search(r"temp_mC=(\d+)", raw)[1]) <= 60000
        assert "[ref=Dot2]" in raw and unique(raw, "VERIFY").endswith(",pass")
        cfg, ck, whole = (fields(unique(raw, tag)) for tag in ("CONFIG", "CHECKSUM", "WHOLE-CHECK"))
        assert cfg["scheme"] == scheme and cfg["fmt"] == "bfp8" and cfg["verified"] == "1"
        assert cfg["input"] == "phi:4" and cfg["seed"] == "7" and cfg["chash"] == ck["chash"]
        assert cfg["auto_" + param] == cfg[param] and cfg["time_whole"] == "1"
        assert cfg["knobs"] == cfg["probe"] == cfg["gemm_probe"] == "none"
        assert all(
            whole[k] == "1" for k in ("identical", "filled", "sentinel", "post_timing", "counts")
        )
        assert whole["steps"] == whole["expected"]
        assert not timing_reasons(raw, legacy=False, stages=["whole", "gemm"])
        (t,) = [v for v in items(raw, "TELEM") if v["stage"] == "whole"]
        assert t["iters"] == "3" and float(t["warm_s"]) >= 10
        choices, times = items(plan, "PLAN"), items(plan, "HOST")
        assert len(choices) == 4 and all(all(cfg[k] == v for k, v in p.items()) for p in choices)
        assert [r["iter"] for r in times] == list("0123")
        large.append(
            dict(
                scheme=scheme,
                **hashes(raw),
                chash=ck["chash"],
                rel=ck["rel_fro"],
                ms=cfg["whole_ms"],
                warm=t["warm_s"],
                drift=t["drift_pct"],
                width=cfg[param],
                products=cfg["npairs" if scheme == "I" else "ngemm"],
                passes="" if scheme == "I" else str(1 + int(cfg["two_pass"])),
                host_ms="|".join(v["ms"] for v in times[1:]),
            )
        )
    raw = get("large-cpu.log")
    cpu_check(raw)
    cpu = fields(unique(raw, "BASELINE"))
    assert cpu["n"] == "14080" and cpu["iters"] == "3" and cpu["backend"] == "OpenBLAS"
    assert "Reference: Dot2" in raw
    large.append(
        dict(
            scheme="cpu",
            **hashes(raw),
            chash=cpu["chash"],
            rel=cpu["rel_fro"],
            ms=cpu["ms"],
            warm=cpu["warm_s"],
            drift="",
            width="",
            products="",
            passes="",
            host_ms="",
        )
    )
    for case in CASES:
        for dev in ("tt", "cpu"):
            raw = get(f"{dev}-{case}.log")
            assert raw.count("Reference: Dot2") == 5
            if dev == "cpu":
                cpu_check(raw)
            else:
                assert int(re.search(r"temp_mC=(\d+)", raw)[1]) <= 60000
                checks = items(raw, "WHOLE-CHECK")
                plans = index(items(raw, "PLANID"), "id")
                programs = index(items(raw, "PROGRAM"), "policy", "round", "i")
                assert len(plans) == len(checks) and len(programs) == 30
                assert checks and all(
                    all(
                        c[k] == "1"
                        for k in ("identical", "filled", "sentinel", "post_timing", "counts")
                    )
                    for c in checks
                )
            ops = items(raw, "INPUT")
            assert [r["i"] for r in ops] == list("01234")
            assert len(items(raw, "BATCH")) == (3 if dev == "cpu" else 6)
            for r in items(raw, "BATCH"):
                assert (r["policy"] == "cpu") == (dev == "cpu")
                batch.append(dict(case=case, **r))
            for r in items(raw, "ITEM"):
                assert (r["policy"] == "cpu") == (dev == "cpu")
                if dev == "tt":
                    program = programs[r["policy"], r["round"], r["i"]]["id"]
                    plan = plans[program,]
                    assert r["b"] == plan["b"] and r["passes"] == plan["passes"]
                    r["moduli"] = plan["moduli"]
                else:
                    r["moduli"] = ""
                accuracy.append(
                    dict(case=case, **ops[int(r["i"])], **{k: v for k, v in r.items() if k != "i"})
                )
    return {
        "large": large,
        "batches": batch,
        "items": accuracy,
        "logs": [{"log": k, "sha256": v} for k, v in files.items()],
    }


def index(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows)
    return result


def positive(v):
    value = float(v)
    assert isfinite(value) and value > 0
    return value


def manuscript(data):
    out = ["% Generated by series/results.py --write."]

    def put(name, value):
        out.append(r"\newcommand{\Series" + name + "}{" + str(value) + "}")

    large = data["large"]
    assert [r["scheme"] for r in large] == ["I", "II", "cpu"]
    assert len({(r["ahash"], r["bhash"]) for r in large}) == 1
    for r in large:
        suffix = r["scheme"]
        assert positive(r["warm"]) >= 10
        if suffix != "cpu":
            assert abs(float(r["drift"])) <= 2
            trials = [positive(t) for t in r["host_ms"].split("|")]
            assert len(trials) == 3
            put("Select" + suffix, f"{mean(trials) / 1000:.2f}")
            put("Width" + suffix, r["width"])
            put("Products" + suffix, r["products"])
        put("Bits" + suffix, f"{-log2(positive(r['rel'])):.2f}")
        put("Time" + suffix, f"{positive(r['ms']):.1f}")
        put("Rate" + suffix, f"{2 * 14080**3 / float(r['ms']) / 1e9:.3f}")
    put("Passes", large[1]["passes"])
    assert len(data["logs"]) == len(index(data["logs"], "log")) == 11
    for r in data["logs"]:
        assert re.fullmatch("[0-9a-f]{64}", r["sha256"])
    batch = index(data["batches"], "case", "policy", "round")
    acc = index(data["items"], "case", "policy", "round", "i")
    assert len(acc) == 135 and len(batch) == 27
    for r in large + list(acc.values()):
        assert all(re.fullmatch("[0-9a-f]{16}", r[k]) for k in ("ahash", "bhash", "chash"))
    rows = []
    seen = set()
    for case, label in zip(CASES, (r"$\varphi=4$", r"$\varphi=8$", "電力")):
        for i in "01234":
            a = acc[case, "each", "0", i]
            pair = a["ahash"], a["bhash"]
            assert pair not in seen
            seen.add(pair)
            repeated = {}
            for policy in POLICIES:
                for repeat in "012":
                    r = acc[case, policy, repeat, i]
                    assert (r["ahash"], r["bhash"]) == pair
                    plan = ("b", "passes", "moduli")
                    assert all(r[k] == acc[case, policy, "0", i][k] for k in plan)
                    if policy != "cpu":
                        assert re.fullmatch(r"\d+:\d+(\|\d+:\d+)*", r["moduli"])
                    if policy == "first" or (policy == "each" and i == "0"):
                        assert all(r[k] == acc[case, "each", "0", "0"][k] for k in plan)
                    key = tuple(r[k] for k in plan)
                    signature = (r["chash"], r["rel"])
                    assert repeated.setdefault(key, signature) == signature
        for policy, jp in zip(POLICIES, ("毎回", "初回", "CPU")):
            reps = [batch[case, policy, k] for k in "012"]
            seq = [acc[case, policy, "0", i] for i in "01234"]
            errors = [positive(r["rel"]) for r in seq]
            total = mean(positive(r["ms"]) for r in reps)
            if policy != "cpu":
                for r in reps:
                    assert positive(r["ms"]) > positive(r["select"]) + positive(r["device"])
                sel = mean(float(r["select"]) for r in reps)
                dev = mean(float(r["device"]) for r in reps)
                cols = [f"{sel:.0f}", f"{dev:.0f}", f"{total - sel - dev:.0f}"]
                widths = [int(r["b"]) for r in seq]
                width = (
                    str(min(widths))
                    if min(widths) == max(widths)
                    else f"{min(widths)}--{max(widths)}"
                )
            else:
                cols = ["---"] * 3
                width = "---"
            passed = sum(e <= 2**-53 for e in errors)
            if case == "power":
                put("Power" + policy.title(), f"{total:.0f}")
                if policy == "first":
                    put("PowerSubtotal", f"{sel + dev:.0f}")
                    put("PowerOther", f"{total - sel - dev:.0f}")
            rows.append(
                " & ".join(
                    [
                        label if policy == "each" else "",
                        jp,
                        width,
                        *cols,
                        f"{total:.0f}",
                        f"{-log2(max(errors)):.2f}",
                        f"{passed}/5",
                    ]
                )
                + r" \\"
            )
        if case != "power":
            rows.append(r"\midrule")
    put("Rows", "%\n" + "\n".join(rows) + "\n")
    return "\n".join(out) + "\n"


def main():
    parser = ArgumentParser()
    parser.add_argument("--raw", type=Path, help="snapshot with log/ subdirectory")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--export", type=Path, help="store a new measurement outside the paper")
    args = parser.parse_args()
    if args.export:
        if not args.raw or args.write:
            parser.error("--export requires --raw without --write")
        args.export.mkdir(parents=True, exist_ok=False)
    if args.raw:
        data = collect(args.raw / "log")
    else:
        data = {}
        for name in ("items", "batches", "large", "logs"):
            with (HERE / (name + ".csv")).open() as f:
                data[name] = list(csv.DictReader(f))
    tex = manuscript(data)
    if not args.export:
        # Conclusions reported for this measurement, not requirements on future runs.
        _, second, cpu = data["large"]
        assert int(second["passes"]) == 2
        assert float(second["ms"]) + mean(map(float, second["host_ms"].split("|"))) < float(
            cpu["ms"]
        )
        for case in CASES:
            rows = [r for r in data["items"] if r["case"] == case and r["round"] == "0"]
            assert any(float(r["rel"]) > 2**-53 for r in rows if r["policy"] == "cpu")
            if case == "power":
                power = [r for r in rows if r["policy"] == "each"]
                assert {(r["b"], r["passes"]) for r in power} == {("53", "1")}
                assert len({r["moduli"] for r in power}) == 5
            for policy in ("each", "first"):
                passed = {
                    r["i"] for r in rows if r["policy"] == policy and float(r["rel"]) <= 2**-53
                }
                expected = "01234" if policy == "each" or case == "power" else "0"
                assert passed == set(expected)
            times = {
                key: mean(
                    float(r["ms"])
                    for r in data["batches"]
                    if r["case"] == case and r["policy"] == key
                )
                for key in POLICIES
            }
            assert times["cpu"] < times["first"] < times["each"]
    outputs = {"results.tex": tex}
    for name, rows in data.items():
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        outputs[name + ".csv"] = buffer.getvalue()
    for name, text in outputs.items():
        path = (args.export or HERE) / name
        if args.write or args.export:
            path.write_text(text)
        if text != path.read_text():
            raise ValueError("mismatch: " + name)
    print("Verified N=14080, 27 batches, 135 outputs, 15 distinct matched inputs.")


if __name__ == "__main__":
    main()

"""Validate warmed host timings, disjoint test batches and their manuscript tables."""

import csv
import re
import sys
from argparse import ArgumentParser
from hashlib import sha256
from io import StringIO
from math import log2
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from series.results import cpu_check, fields, index, items, positive, unique

CASES = ("4", "8")
POLICIES = ("each", "first", "calibrated", "cpu")
JOBS = [
    "4-II",
    "4-I",
    "4-cpu",
    "uniform-cpu",
    "uniform-I",
    "uniform-II",
    "4-cpu.2",
    "4-II.2",
    "4-II.3",
    "4-cpu.3",
]
TABLES = ("timings", "calibration", "batches", "items", "paired", "fixed", "logs")
TARGET = 2.0**-53


def read(path):
    with (HERE / (path + ".csv")).open() as f:
        return list(csv.DictReader(f))


def good_checks(raw):
    checks = items(raw, "WHOLE-CHECK")
    assert checks and all(
        all(c[k] == "1" for k in ("identical", "filled", "sentinel", "post_timing", "counts"))
        for c in checks
    )
    return len(checks)


def moduli(raw):
    (m,) = re.findall(r"^moduli: .*? m=\{([^}]*)\}", raw, re.MULTILINE)
    return m


def extract_pair(raw, process, expected):
    cfg = fields(unique(raw, "CONFIG"))
    assert (cfg["scheme"], cfg["fmt"], cfg["input"], cfg["seed"]) == ("II", "bfp8", "phi:4", "7")
    assert (cfg["b"], cfg["s"], cfg["two_pass"], cfg["ngemm"]) == ("65", "15", "1", "34")
    assert moduli(raw) == expected and good_checks(raw) == 1
    _, a, b = raw.split("VARIANT,policy=")
    for position, part in enumerate((a, b), 1):
        policy = part.splitlines()[0]
        ab = fields(unique(part, "INPUT"))
        assert ab.pop("n") == "14080"
        runs = items(part, "HOSTRUN")
        outputs = items(part, "OUTPUT")
        assert [r["round"] for r in runs] == ["-1", "0", "1", "2"]
        assert [r["round"] for r in outputs] == ["0", "1", "2"]
        for t, y in zip(runs[1:], outputs):
            assert y["chash"] == cfg["chash"]
            yield dict(
                process=process, position=str(position), policy=policy, **ab, chash=y["chash"], **t
            )


def collect(folder):
    out = {k: [] for k in TABLES}

    def get(name):
        data = (folder / name).read_bytes()
        out["logs"].append({"log": name, "sha256": sha256(data).hexdigest()})
        raw = data.decode()
        assert int(re.search(r"temp_mC=(\d+)", raw)[1]) <= 60000
        return raw

    baseline_moduli = set()
    for job in JOBS:
        base, _, proc = job.partition(".")
        case, scheme = base.split("-")
        raw = get(job + ".log")
        ab = fields(unique(raw, "INPUT"))
        assert ab.pop("n") == "14080"
        runs = items(raw, "HOSTRUN")
        if scheme == "cpu":
            cpu_check(raw)
            assert float(fields(unique(raw, "WARM"))["ms"]) >= 10000
            for r in runs:
                r.update(select="", upload="", device="", download="")
        else:
            assert good_checks(raw) == 1 and runs.pop(0)["round"] == "-1"
            cfg = fields(unique(raw, "CONFIG"))
            assert cfg["scheme"] == scheme and cfg["fmt"] == "bfp8"
            if scheme == "I":
                assert cfg["p"] == ("12" if case == "4" else "10")
            else:
                assert (cfg["b"], cfg["two_pass"]) == (("65", "1") if case == "4" else ("54", "0"))
        if base == "4-II":
            baseline_moduli.add(moduli(raw))
        outputs = items(raw, "OUTPUT")
        assert len(runs) == len(outputs) == 3
        for j, (r, c) in enumerate(zip(runs, outputs)):
            assert r["round"] == c["round"] == str(j)
            out["timings"].append(
                dict(case=case, scheme=scheme, process=proc or "1", **ab, chash=c["chash"], **r)
            )

    for case in CASES:
        for kind in ("tt", "cpu"):
            raw = get(f"new-{kind}-{case}.log")
            assert raw.count("Reference: Dot2") == 5
            if kind == "cpu":
                cpu_check(raw)
            else:
                plans = index(items(raw, "PLANID"), "id")
                programs = index(items(raw, "PROGRAM"), "policy", "round", "i")
                assert good_checks(raw) == len(plans) and len(programs) == 45
                train = items(raw, "TRAIN")
                assert [r["i"] for r in train] == list("01234")
                cal = items(raw, "CALIBRATION")
                assert [r["round"] for r in cal] == ["-1", "0", "1", "2"]
                for r in cal[1:]:
                    out["calibration"].append(
                        dict(
                            case=case,
                            **r,
                            **{k: "|".join(x[k] for x in train) for k in ("ahash", "bhash")},
                        )
                    )
            inputs = items(raw, "INPUT")
            assert [r["i"] for r in inputs] == list("01234")
            for r in items(raw, "BATCH"):
                assert (r["policy"] == "cpu") == (kind == "cpu")
                out["batches"].append(dict(case=case, **r))
            for r in items(raw, "ITEM"):
                assert (r["policy"] == "cpu") == (kind == "cpu")
                if kind == "tt":
                    plan = plans[programs[r["policy"], r["round"], r["i"]]["id"],]
                    assert (plan["b"], plan["passes"]) == (r["b"], r["passes"])
                    r["moduli"] = plan["moduli"]
                else:
                    r["moduli"] = ""
                out["items"].append(dict(case=case, **inputs[int(r.pop("i"))], **r))
    (expected,) = baseline_moduli
    for process in "1234":
        raw = get(f"paired-{process}.log")
        out["paired"].extend(extract_pair(raw, process, expected))
    for process in "1234":
        raw = get(f"fixed-I-{process}.log")
        cfg = fields(unique(raw, "CONFIG"))
        assert (cfg["scheme"], cfg["fmt"], cfg["input"], cfg["seed"]) == ("I", "bfp8", "phi:4", "7")
        assert (cfg["p"], cfg["L"], cfg["npairs"], cfg["auto_p"]) == ("12", "11", "78", "0")
        assert good_checks(raw) == 1
        ab = fields(unique(raw, "INPUT"))
        assert ab.pop("n") == "14080"
        runs = items(raw, "HOSTRUN")
        assert [r["round"] for r in runs] == ["-1", "0", "1", "2"]
        for r, c in zip(runs[1:], items(raw, "OUTPUT"), strict=True):
            assert r["round"] == c["round"] and c["chash"] == cfg["chash"]
            out["fixed"].append(dict(process=process, **ab, chash=c["chash"], **r))
    return out


def pair(r):
    return r["ahash"], r["bhash"]


def references():
    refs = {(r["scheme"], "4"): r for r in read("../series/large")}
    (cpu,) = [
        r
        for r in read("../workloads/results")
        if (r["n"], r["case"], r["scheme"]) == ("14080", "uniform", "OpenBLAS")
    ]
    refs["cpu", "uniform"] = dict(cpu, rel=cpu["rel_fro"])
    for r in read("../measurements"):
        if (r["series"], r["fmt"], r["n"]) == ("uniform", "bfp8", "14080"):
            refs[r["scheme"], "uniform"] = dict(
                r, ahash=cpu["ahash"], bhash=cpu["bhash"], rel=r["rel_fro"]
            )
    assert len(refs) == 6
    return refs


def check_call(row, ref, select):
    assert pair(row) == pair(ref) and row["chash"] == ref["chash"]
    selected = float(row["select"])
    assert selected > 0 if select else selected == 0
    parts = selected + sum(positive(row[k]) for k in ("upload", "device", "download"))
    assert abs(positive(row["total"]) - parts) < 3e-6


def seconds(runs, k):
    return mean(float(r[k]) for r in runs) / 1000


def time_row(prefix, runs, ref, cpu=False):
    total = seconds(runs, "total")
    if cpu:
        parts = ["---", "---", f"{total:.3f}", "---"]
    else:
        parts = [
            f"{seconds(runs, k):.3f}" if seconds(runs, k) else "---"
            for k in ("select", "upload", "device", "download")
        ]
    return (
        " & ".join(
            [
                prefix,
                *parts,
                f"{total:.3f}",
                f"{2 * 14080**3 / total / 1e12:.3f}",
                f"{-log2(positive(ref['rel'])):.2f}",
            ]
        )
        + r" \\"
    )


def selector_comparison(data, put, ref):
    records = index(data["paired"], "process", "policy", "round")
    assert len(records) == 24
    rows = []
    elapsed = {}
    for policy, tag, label in (("each", "Each", "毎回選択"), ("reuse", "Reuse", "設定を再利用")):
        runs = []
        for process in "1234":
            for j in "012":
                r = records[process, policy, j]
                first = (process in "14") == (policy == "each")
                assert r["position"] == ("1" if first else "2")
                check_call(r, ref, policy == "each")
                runs.append(r)
        elapsed[policy] = seconds(runs, "total")
        put("Paired" + tag, f"{elapsed[policy]:.3f}")
        if policy == "each":
            put("PairedSelect", f"{seconds(runs, 'select'):.3f}")
        rows.append(time_row(r"\multicolumn{2}{l}{" + label + "}", runs, ref))
    put("PairedRows", "\n" + "\n".join(rows) + "\n")
    put("PairedSaving", f"{elapsed['each'] - elapsed['reuse']:.3f}")
    put("PairedRatio", f"{elapsed['each'] / elapsed['reuse']:.2f}")


def large(data, put):
    times = index(data["timings"], "case", "scheme", "process", "round")
    assert len(times) == 30
    refs = references()
    rows = []
    fixed = index(data["fixed"], "process", "round")
    assert len(fixed) == 12
    fixed_rows = []
    for case, label, tag in (("uniform", "一様", "Uniform"), ("4", r"$\varphi=4$", "Wide")):
        if rows:
            rows.append(r"\midrule")
        assert len({pair(refs[s, case]) for s in ("I", "II", "cpu")}) == 1
        for scheme in ("I", "II", "cpu"):
            ref = refs[scheme, case]
            suffix = tag + scheme
            procs = "123" if case == "4" and scheme != "I" else "1"
            runs = [times[case, scheme, p, j] for p in procs for j in "012"]
            for r in runs:
                if scheme == "cpu":
                    assert pair(r) == pair(ref) and r["chash"] == ref["chash"]
                    positive(r["total"])
                else:
                    check_call(r, ref, case == "4")
            total = seconds(runs, "total")
            put(suffix, f"{total:.3f}")
            if len(procs) > 1:
                av = [seconds([r for r in runs if r["process"] == p], "total") for p in procs]
                put(suffix + "Range", f"{min(av):.3f}--{max(av):.3f}")
            if scheme == "II":
                io = seconds(runs, "upload") + seconds(runs, "download")
                put(tag + "Transfers", f"{io:.3f}")
                if case == "uniform":
                    cpu = seconds([times[case, "cpu", "1", j] for j in "012"], "total")
                    put("Speedup", f"{cpu / total:.2f}")
                    put("UniformIOShare", f"{100 * io / total:.1f}")
            prefix = (label if scheme == "I" else "") + " & " + scheme.upper()
            rows.append(time_row(prefix, runs, ref, cpu=scheme == "cpu"))
            # Figure 6 uses directly timed fixed-plan calls. Never subtract
            # the selector from a call that chose parameters during timing.
            if case == "4" and scheme != "cpu":
                if scheme == "I":
                    runs = [fixed[p, j] for p in "1234" for j in "012"]
                else:
                    runs = [r for r in data["paired"] if r["policy"] == "reuse"]
                assert len(runs) == 12
                for r in runs:
                    check_call(r, ref, False)
                means = [seconds([r for r in runs if r["process"] == p], "total") for p in "1234"]
                put("Fixed" + scheme + "Range", f"{min(means):.3f}--{max(means):.3f}")
            if scheme != "cpu":
                fixed_rows.append(time_row(prefix, runs, ref))
            if scheme == "II":
                fixed_total = seconds(runs, "total")
                put("Fixed" + tag + "Rate", f"{2 * 14080**3 / fixed_total / 1e12:.3f}")
                if case == "4":
                    io = seconds(runs, "upload") + seconds(runs, "download")
                    put("FixedWideIOShare", f"{100 * io / fixed_total:.1f}")
    uniform = [times["uniform", "II", "1", j] for j in "012"]
    wide = [times["4", "II", p, j] for p in "123" for j in "012"]
    delta = seconds(wide, "total") - seconds(uniform, "total")
    put("Delta", f"{delta:.3f}")
    put("WideSelect", f"{seconds(wide, 'select'):.3f}")
    put("SelectShare", f"{100 * seconds(wide, 'select') / delta:.1f}")
    selector_comparison(data, put, refs["II", "4"])
    put("Rows", "\n" + "\n".join(rows) + "\n")
    put("FixedRows", "\n" + "\n".join(fixed_rows) + "\n")


def paired(rows):
    return [
        (r["case"], pair(r), positive(r["rel"]), positive(rows_cpu["rel"])) for r, rows_cpu in rows
    ]


def history(put):
    # Apply both criteria per input, before rounding or merging experimental groups.
    study = read("../robustness/accuracy")
    current = [r for r in study if r["scheme"] == "II" and r["policy"] == "current"]
    cpu = {pair(r): r for r in read("../robustness/cpu")}
    scores = [
        (r["case"], pair(r), positive(r["rel_fro"]), positive(cpu[pair(r)]["rel_fro"]))
        for r in current
    ]
    assert len(scores) == 37
    prior = index(read("../series/items"), "case", "policy", "round", "i")
    batches = read("../series/batches")
    for case, name in zip(("4", "8", "power"), ("Four", "Eight", "Power")):
        rows = [prior[case, "each", "0", i] for i in "01234"]
        cpus = [prior[case, "cpu", "0", i] for i in "01234"]
        assert list(map(pair, rows)) == list(map(pair, cpus))
        scores.extend(paired(zip(rows, cpus)))
        if case != "power":
            widths = [int(r["b"]) for r in rows]
            assert widths[0] < min(widths[1:])
            put("Widths" + name, "，".join(map(str, widths)))
        other = [
            float(r["ms"]) - float(r["select"])
            for r in batches
            if r["case"] == case and r["policy"] == "first"
        ]
        assert len(other) == 3 and min(other) > max(
            float(r["ms"]) for r in batches if r["case"] == case and r["policy"] == "cpu"
        )
        put("Net" + name, f"{mean(other):.1f}")
    summarize(scores, put, "Prior")
    return current, scores


def summarize(scores, put, tag):
    assert len({ab for _, ab, _, _ in scores}) == len(scores)
    for key, part in (("", scores), ("Eight", [v for v in scores if v[0] == "8"])):
        put(tag + key + "Count", len(part))
        put(tag + key + "Pass", sum(e <= TARGET for _, _, e, _ in part))
        put(tag + key + "Both", sum(e <= min(TARGET, c) for _, _, e, c in part))


def plan(row):
    return row["b"], row["passes"], row["moduli"]


def heldout(data, put, current, scores):
    train = index(current, "case", "sample")
    cal = index(data["calibration"], "case", "round")
    batch = index(data["batches"], "case", "policy", "round")
    obs = index(data["items"], "case", "policy", "round", "i")
    assert (len(cal), len(batch), len(obs)) == (6, 24, 120)
    rows = []
    for case, tag in zip(CASES, ("Four", "Eight")):
        source = [train[case, str(i)] for i in range(7, 12)]
        k = max(range(5), key=lambda i: int(source[i]["b"]))
        picked = source[k]
        for j in "012":
            c = cal[case, j]
            assert int(c["pick"]) == k
            for col in ("ahash", "bhash"):
                assert c[col].split("|") == [r[col] for r in source]
            assert c["widths"].split("|") == [r["b"] for r in source]
        setup = mean(positive(cal[case, j]["ms"]) for j in "012")
        put("Setup" + tag, round(setup))
        put("Seed" + tag, picked["sample"])
        put("Plan" + tag, picked["b"])
        symbols = {"*": "0", "w": "2", "S": "5"}
        moduli = "|".join(m[:-1] + ":" + symbols[m[-1]] for m in picked["moduli"].split(","))
        fixed = picked["b"], str(1 + int(picked["two_pass"])), moduli
        first = plan(obs[case, "each", "0", "0"])
        if rows:
            rows.append(r"\midrule")
        for policy, label in zip(POLICIES, ("毎回", "初回", "事前", "CPU")):
            group = [obs[case, policy, "0", i] for i in "01234"]
            for j in "012":
                b = batch[case, policy, j]
                assert float(b["select"]) >= 0 and (float(b["select"]) > 0) == (
                    policy in ("each", "first")
                )
                assert (float(b["device"]) > 0) == (policy != "cpu")
                assert positive(b["ms"]) > float(b["select"]) + float(b["device"])
                for i in "01234":
                    r = obs[case, policy, j, i]
                    assert pair(r) == pair(obs[case, "cpu", "0", i])
                    assert all(
                        re.fullmatch("[0-9a-f]{16}", r[col]) for col in ("ahash", "bhash", "chash")
                    )
                    assert r == dict(group[int(i)], round=j)
                    if policy == "calibrated":
                        assert plan(r) == fixed
                    if policy == "first":
                        assert plan(r) == first
            errors = [positive(r["rel"]) for r in group]
            n = sum(e <= TARGET for e in errors)
            avg = mean(float(batch[case, policy, j]["ms"]) for j in "012")
            if policy == "calibrated":
                put("WithSetup" + tag, round(avg + setup))
            widths = sorted({int(r["b"]) for r in group})
            width = (
                "---"
                if policy == "cpu"
                else (str(widths[0]) if len(widths) == 1 else f"{widths[0]}--{widths[-1]}")
            )
            rows.append(
                " & ".join(
                    [
                        r"$\varphi=" + case + "$" if policy == "each" else "",
                        label,
                        width,
                        f"{avg:.0f}",
                        f"{-log2(max(errors)):.2f}",
                        f"{n}/5",
                    ]
                )
                + r" \\"
            )
        scores.extend(
            paired((obs[case, "each", "0", i], obs[case, "cpu", "0", i]) for i in "01234")
        )
    put("TestRows", "\n" + "\n".join(rows) + "\n")
    summarize(scores, put, "All")
    behind = [case for case, _, e, c in scores if e > c]
    put("Behind", len(behind))
    put("BehindEight", behind.count("8"))


def manuscript(data):
    out = ["% Generated by host/results.py --write."]

    def put(name, value):
        out.append(r"\newcommand{\Host" + name + "}{" + str(value) + "}")

    expected = {job + ".log" for job in JOBS}
    expected.update(f"new-{kind}-{case}.log" for kind in ("tt", "cpu") for case in CASES)
    expected.update(f"paired-{process}.log" for process in "1234")
    expected.update(f"fixed-I-{process}.log" for process in "1234")
    assert set(index(data["logs"], "log")) == {(name,) for name in expected}
    assert all(re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in data["logs"])
    large(data, put)
    current, scores = history(put)
    heldout(data, put, current, scores)
    return "\n".join(out) + "\n"


def check_conclusions(data):
    # These comparisons are specific to the prose for this version. Allow
    # reproduction measurements to differ when exporting to a new directory.
    for proc in "1234":
        runs = [r for r in data["paired"] if r["process"] == proc]
        assert seconds([r for r in runs if r["policy"] == "each"], "total") > seconds(
            [r for r in runs if r["policy"] == "reuse"], "total"
        )
    times = index(data["timings"], "case", "scheme", "process", "round")

    def averages(case, scheme, procs):
        return [mean(positive(times[case, scheme, p, j]["total"]) for j in "012") for p in procs]

    assert averages("uniform", "II", "1")[0] < averages("uniform", "cpu", "1")[0]
    assert min(averages("4", "II", "123")) > max(averages("4", "cpu", "123"))
    cpu4 = mean(averages("4", "cpu", "123")) / 1000
    fixed_ii = [r for r in data["paired"] if r["policy"] == "reuse"]
    selected_ii = [r for r in data["paired"] if r["policy"] == "each"]
    assert seconds(data["fixed"], "total") < cpu4 < mean(averages("4", "I", "1")) / 1000
    assert seconds(fixed_ii, "total") < cpu4 < seconds(selected_ii, "total")
    for (scheme, _), ref in references().items():
        assert (positive(ref["rel"]) <= TARGET) == (scheme != "cpu")
    obs = index(data["items"], "case", "policy", "round", "i")
    for case in CASES:
        widths = [int(obs[case, "each", "0", i]["b"]) for i in "01234"]
        assert widths[0] > max(widths[1:])
        assert all(
            positive(obs[case, policy, "0", i]["rel"]) <= TARGET
            for i in "01234"
            for policy in POLICIES
            if policy != "cpu"
        )
        means = {
            policy: mean(
                positive(r["ms"])
                for r in data["batches"]
                if r["case"] == case and r["policy"] == policy
            )
            for policy in POLICIES
        }
        assert means["cpu"] < means["calibrated"] < means["each"]
        setup = mean(positive(r["ms"]) for r in data["calibration"] if r["case"] == case)
        assert means["calibrated"] + setup >= means["each"]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument("--write", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Python assertions required")
    data = collect(args.raw / "log") if args.raw else {k: read(k) for k in TABLES}
    files = {"results.tex": manuscript(data)}
    if not args.export:
        check_conclusions(data)
    for key, rows in data.items():
        buf = StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        files[key + ".csv"] = buf.getvalue()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = (args.export or HERE) / name
        if args.export or args.write:
            path.write_text(content)
        if content != path.read_text():
            raise ValueError("mismatch: " + name)
    print(
        "Verified 30 host timings, 24 paired trials and 12 fixed I calls at 14080, "
        "24 batches, 120 outputs and 62 distinct paired inputs at 3520."
    )


if __name__ == "__main__":
    main()

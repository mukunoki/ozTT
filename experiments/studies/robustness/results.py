"""Extract and check the supplementary BFP8_b experiments. No device required."""

import argparse
import csv
from hashlib import sha256
import io
from math import floor, isfinite, log2
from pathlib import Path
import re
import sys
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from collect import fields, unique
from lib.oz_logs import timing_reasons
from lib.logparse import result_raw_rows, stages_checked

FLAGS = dict(
    plain="OZ2_NO_FUSE_COMPOSE+OZ2_NO_MID_FOLD",
    full="none",
    horner="OZ2_NO_HORNER",
    fuse="OZ2_NO_FUSE_COMPOSE",
    mid="OZ2_NO_MID_FOLD",
    res16="OZ2_NO_RES16",
    crt="OZ2_NO_CRT_FAST",
    fp64="OZ_NO_SFPU_ASM",
)
CASES = ("uniform", "0.5", "1", "2", "4", "8", "cancel", "bike")
LABEL = dict(uniform="一様乱数", bike="利用記録", cancel="相殺")
SCHEMES = ("I", "II")
ROUNDS = (1, 2, 3)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_or_check(name, rows, write):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = HERE / name
    if write:
        path.write_text(s.getvalue())
    assert path.read_text() == s.getvalue(), name


def measured(f, scheme, n):
    raw = f.read_text()
    cfg = fields(unique(raw, "CONFIG"))
    assert cfg["fmt"] == "bfp8" and cfg["scheme"] == scheme
    assert cfg["probe"] == cfg["gemm_probe"] == "none"
    tag = "ozaki2_full" if scheme == "II" else "ozaki_full"
    (result,) = result_raw_rows(raw, tag)
    assert all(int(result[k]) == n for k in "MNK")
    return raw, cfg, result


def loginfo(f):
    return dict(log=f.name, sha256=sha256(f.read_bytes()).hexdigest())


def moduli(raw):
    return re.search(r"\bm=\{([^}]+)\}", raw)[1]


def attempts(root, runs):
    """Account for all trials, including any rejected by the clock test."""
    folder = root / "ablation"
    seen = set()
    for r in runs:
        stem = f"r{r['round']}-{r['mode']}"
        for f in sorted(folder.glob(f"{stem}-*.log")):
            raw, cfg, _ = measured(f, "II", 14080)
            assert cfg["knobs"] == r["knob"]
            telem = [fields(s) for s in raw.splitlines() if s.startswith("TELEM,")]
            (whole,) = [s for s in telem if s["stage"] == "whole"]
            reasons = timing_reasons(raw, legacy=False, stages=["whole", "gemm"])
            assert cfg["chash"] == r["chash"]
            seen.add(f.name)
            yield dict(
                round=r["round"],
                mode=r["mode"],
                accepted=str(int(not reasons)),
                whole_ms=cfg["whole_ms"],
                whole_drift_pct=whole["drift_pct"],
                reason=" | ".join(reasons),
                chash=cfg["chash"],
                **loginfo(f),
            )
    assert seen == {f.name for f in folder.glob("*.log")}


def validate_attempts(trials, runs):
    assert len(trials) == len({r["sha256"] for r in trials})
    assert {(r["round"], r["mode"]) for r in trials} == {(r["round"], r["mode"]) for r in runs}
    for r in runs:
        group = [a for a in trials if a["round"] == r["round"] and a["mode"] == r["mode"]]
        assert 1 <= len(group) <= 3
        for i, a in enumerate(group, 1):
            assert a["log"] == f"r{r['round']}-{r['mode']}-{i}.log"
            assert a["chash"] == r["chash"]
            assert a["accepted"] == str(int(not a["reason"])) == str(int(i == len(group)))
        assert all(r[k] == group[-1][k] for k in ("log", "sha256", "whole_ms"))
        assert r["drift_pct"] == group[-1]["whole_drift_pct"]


def ablation(root, rep, mode):
    folder = root / "ablation"
    stem = f"r{rep}-{mode}"
    name = (folder / f"{stem}.ok").read_text().strip()
    assert re.fullmatch(stem + r"-[123]\.log", name)
    f = folder / name
    raw, cfg, result = measured(f, "II", 14080)
    assert unique(raw, "VERIFY") == "VERIFY,ozaki2_full,skipped" and cfg["verified"] == "0"
    assert cfg["knobs"] == FLAGS[mode] and cfg["time_whole"] == "1"
    assert cfg["seed"] == "7" and cfg["input"] == "uniform" and cfg["auto_b"] == "0"
    assert cfg["dev_grid"] == cfg["gemm_grid"] == "11x10" and cfg["fidelity"] == "LoFi"
    assert cfg["b"] == result["b"] == "54" and cfg["ngemm"] == result["ngemm"] == "30"
    assert cfg["s"] == "14" and cfg["two_pass"] == "0"
    check = fields(unique(raw, "WHOLE-CHECK"))
    assert all(check[k] == "1" for k in ("filled", "identical", "sentinel", "post_timing", "counts"))
    assert int(check["steps"]) == int(check["expected"]) > 0
    counts = {k: int(check[k].split("/")[0]) for k in ("head", "gemm", "accum", "compose", "recon")}
    assert counts["head"] == counts["recon"] == 1 and counts["accum"] == 0
    assert sum(counts.values()) == int(check["steps"])
    assert not timing_reasons(raw, legacy=False, stages=["whole", "gemm"]), name
    stages, issues = stages_checked(raw, "II")
    assert not issues and stages, (name, issues)
    telem = [fields(line) for line in raw.splitlines() if line.startswith("TELEM,")]
    (whole,) = [t for t in telem if t["stage"] == "whole"]
    (gemm,) = [t for t in telem if t["stage"] == "gemm"]
    assert whole["iters"] == "3" and float(whole["warm_s"]) >= 10
    item = dict(
        round=str(rep),
        mode=mode,
        knob=cfg["knobs"],
        start_C=f'{int(re.search("temp_mC=([0-9]+)",raw)[1])/1000:.3f}',
        whole_ms=cfg["whole_ms"],
        TFLOPS=f'{2*14080**3/1e9/float(cfg["whole_ms"]):.6f}',
        whole_MHz=whole["aiclk_mean"],
        gemm_MHz=gemm["aiclk_mean"],
        drift_pct=whole["drift_pct"],
        warm_s=whole["warm_s"],
    )
    for stage in ("slice", "gemm", "compose", "recon"):
        item[stage + "_ms"] = f"{stages[stage]:.4f}"
    item.update(
        {
            k: cfg[k]
            for k in ("nout", "mid_fold", "horner", "fused_sq", "residue16", "bw", "panels", "bands")
        }
    )
    item.update(
        calls=str(counts["gemm"]),
        compose_calls=str(counts["compose"]),
        steps=check["steps"],
        moduli=moduli(raw),
        chash=cfg["chash"],
        **loginfo(f),
    )
    return item


def conditions():
    for case in CASES:
        for sample in range(7, 9 if case == "bike" else 12):
            for scheme in SCHEMES:
                yield case, str(sample), scheme, "current"
                if sample != 7 and case != "uniform":
                    yield case, str(sample), scheme, "reuse"


def cross_conditions():
    # Exploratory supplement. The sample 7 -> other directions are already in conditions().
    for case in ("4", "8", "bike"):
        inputs = range(7, 9 if case == "bike" else 12)
        for source in inputs[1:]:
            for sample in inputs:
                if sample != source:
                    for scheme in SCHEMES:
                        yield case, str(sample), scheme, f"reuse{source}"


def plan_id(sample, policy):
    return sample if policy == "current" else (policy.removeprefix("reuse") or "7")


def accuracy(root, case, sample, scheme, policy):
    f = root / "seeds" / f"{sample}-{case}-{scheme}-{policy}.log"
    raw, cfg, result = measured(f, scheme, 3520)
    assert cfg["timing"] == "cold" and cfg["min_bits"] == "1" and cfg["verified"] == "1"
    assert cfg["seed"] == sample and cfg["plan_sample"] == plan_id(sample, policy)
    assert cfg["knobs"] == "none" and "[ref=Dot2]" in raw
    key = "p" if scheme == "I" else "b"
    assert cfg["auto_" + key] == ("0" if case == "uniform" else cfg[key])
    assert cfg["input"] == ("uniform" if case in LABEL else "phi:" + case)
    ops = [fields(s) for s in raw.splitlines() if s.startswith("OPERANDS,")]
    assert len(ops) == (1 if policy == "current" else 2)
    assert ops[0]["sample"] == cfg["plan_sample"] and ops[-1]["sample"] == sample
    assert all(o["case"] == (case if case in ("bike", "cancel") else "random") for o in ops)
    ck = fields(unique(raw, "CHECKSUM"))
    assert cfg["chash"] == ck["chash"]
    bits = -log2(float(ck["rel_fro"]))
    assert result["bits"] == f"{bits:.2f}"
    assert unique(raw, "VERIFY").endswith(",pass" if bits >= 1 else ",fail")
    return dict(
        case=case,
        sample=sample,
        scheme=scheme,
        policy=policy,
        plan_sample=cfg["plan_sample"],
        p=cfg.get("p", ""),
        b=cfg.get("b", ""),
        s=cfg.get("s", ""),
        two_pass=cfg.get("two_pass", ""),
        products=cfg["npairs" if scheme == "I" else "ngemm"],
        moduli=moduli(raw) if scheme == "II" else "",
        bits=f"{bits:.6f}",
        passed53=str(int(float(ck["rel_fro"]) <= 2**-53)),
        rel_fro=ck["rel_fro"],
        maxrel=ck["maxrel"],
        chash=ck["chash"],
        ahash=ops[-1]["ahash"],
        bhash=ops[-1]["bhash"],
        plan_A=ops[0]["ahash"],
        plan_B=ops[0]["bhash"],
        **loginfo(f),
    )


def cpu(root, case, sample):
    f = root / "cpu" / f"{sample}-{case}.log"
    raw = f.read_text()
    version = fields(unique(raw, "DEVICE"))
    assert (
        "OpenBLAS 0.3.20" in version["version"]
        and "SkylakeX" in version["version"]
        and version["threads"] == "8"
    )
    op = fields(unique(raw, "OPERANDS"))
    assert op["sample"] == sample and op["n"] == "3520"
    ck = fields(unique(raw, "CPU"))
    return dict(case=case, sample=sample, **ck, ahash=op["ahash"], bhash=op["bhash"], **loginfo(f))


def validate_runs(rows, main):
    expected = {(str(i), mode) for i in ROUNDS for mode in FLAGS}
    assert len(rows) == len(expected) == len({r["sha256"] for r in rows})
    assert {(r["round"], r["mode"]) for r in rows} == expected
    for r in rows:
        assert r["chash"] == main["chash"] and r["moduli"] == main["moduli"]
        assert r["knob"] == FLAGS[r["mode"]]
        assert r["panels"] == "4x4" and r["bw"] == "20" and r["bands"] == "1"
        assert float(r["start_C"]) <= 60 and float(r["warm_s"]) >= 10 and abs(float(r["drift_pct"])) <= 2
        assert all(
            isfinite(float(r[k])) and float(r[k]) > 0 for k in ("whole_ms", "whole_MHz", "gemm_MHz")
        )
        assert r["TFLOPS"] == f'{2*14080**3/1e9/float(r["whole_ms"]):.6f}'
        assert int(r["calls"]) == 16 * int(r["nout"])
        assert int(r["steps"]) == int(r["calls"]) + int(r["compose_calls"]) + 2
        if r["mode"] == "full":
            assert all(
                r[k] == main[k] for k in ("nout", "mid_fold", "horner", "fused_sq", "residue16", "steps")
            )
        if r["mode"] in ("plain", "mid"):
            assert r["mid_fold"] == "0"
        if r["mode"] in ("plain", "horner", "fuse"):
            assert r["horner"] == "0"
        if r["mode"] in ("plain", "fuse"):
            assert r["fused_sq"] == "0" and float(r["compose_ms"]) > 0
        if r["mode"] == "res16":
            assert r["residue16"] == "0"
    for mode in FLAGS:
        for k in ("calls", "steps", "nout", "mid_fold", "horner", "fused_sq", "residue16"):
            assert len({r[k] for r in rows if r["mode"] == mode}) == 1


def validate_samples(acc, cpus, uniform, prior, cross=None):
    def key(r):
        return (r["case"], r["sample"], r["scheme"], r["policy"])

    bykey = {key(r): r for r in acc}
    base = {(r["case"], r["sample"]): r for r in cpus}
    assert len(bykey) == len(acc) and set(bykey) == set(conditions())
    assert len(cpus) == len(base) and set(base) == {k[:2] for k in bykey}
    assert len({(r["ahash"], r["bhash"]) for r in cpus}) == len(cpus) == 37
    if cross is not None:
        assert len(cross) == len(set(cross_conditions())) == 66
        assert set(map(key, cross)) == set(cross_conditions())
        bykey.update({key(r): r for r in cross})
    assert len({r["sha256"] for r in bykey.values()}) == len(bykey)
    for r in cpus + list(bykey.values()):
        assert all(re.fullmatch("[0-9a-f]{16}", r[k]) for k in ("chash", "ahash", "bhash"))
        assert re.fullmatch("[0-9a-f]{64}", r["sha256"])
        assert f'{-log2(float(r["rel_fro"])):.6f}' == r["bits"]
        if r["sample"] == "7" and r.get("policy", "current") == "current":
            scheme = r.get("scheme", "OpenBLAS")
            old = (
                uniform[scheme]
                if r["case"] == "uniform" and scheme != "OpenBLAS"
                else prior[r["case"], scheme]
            )
            assert old["chash"] == r["chash"] and float(old["rel_fro"]) == float(r["rel_fro"]), (
                key(r) if "scheme" in r else r
            )
            if "ahash" in old:
                assert all(r[k] == old[k] for k in ("ahash", "bhash"))
    outputs = {}
    for k, r in bykey.items():
        case, sample, scheme, policy = k
        plan = plan_id(sample, policy)
        assert r["plan_sample"] == plan
        assert r["passed53"] == str(int(float(r["rel_fro"]) <= 2**-53))
        assert (r["ahash"], r["bhash"]) == (base[k[:2]]["ahash"], base[k[:2]]["bhash"])
        assert (r["plan_A"], r["plan_B"]) == (base[case, plan]["ahash"], base[case, plan]["bhash"])
        q = bykey[case, plan, scheme, "current"]
        opts = ("p", "b", "s", "two_pass", "moduli", "products")
        assert all(r[col] == q[col] for col in opts)
        # All identical input and parameter combinations must agree, even for
        # two transferred plans that both differ from the current plan.
        sig = (case, sample, scheme) + tuple(r[col] for col in opts)
        obs = (r["chash"], r["rel_fro"], r["maxrel"])
        assert outputs.setdefault(sig, obs) == obs, k
        if case == "uniform":
            assert all(r[col] == uniform[scheme][col] for col in opts)


def breakeven(prior):
    # Strict inequality: r must exceed t_select / (t_cpu - t_device).
    rows = []
    for case in CASES[1:]:
        host = prior[case, "OpenBLAS"]
        for scheme in SCHEMES:
            r = prior[case, scheme]
            t = mean(map(float, r["host_trials_ms"].split("|")))
            dev = float(r["ms"])
            baseline = float(host["ms"])
            assert t > 0 and baseline > dev > 0
            count = 1 + floor(t / (baseline - dev))
            assert dev + t / count < baseline <= dev + t / (count - 1)
            rows.append(
                dict(
                    case=case,
                    scheme=scheme,
                    select_ms=f"{t:.6f}",
                    device_ms=r["ms"],
                    cpu_ms=host["ms"],
                    cpu_bits=host["bits"],
                    tt_bits=r["bits"],
                    min_uses=count,
                    ms_per_product=f"{dev+t/count:.4f}",
                    uses_for_selection_below_device=1 + floor(t / dev),
                )
            )
    return rows


def summarize(rows):
    stats = []
    for case in CASES:
        for scheme in SCHEMES:
            for policy in ("current", "reuse"):
                group = [
                    r for r in rows if (r["case"], r["scheme"], r["policy"]) == (case, scheme, policy)
                ]
                if not group:
                    continue
                bits = [-log2(float(r["rel_fro"])) for r in group]
                stats.append(
                    dict(
                        case=case,
                        scheme=scheme,
                        policy=policy,
                        passes=sum(int(r["passed53"]) for r in group),
                        trials=len(group),
                        min_bits=f"{min(bits):.4f}",
                        median_bits=f"{median(bits):.4f}",
                        max_bits=f"{max(bits):.4f}",
                        below53="|".join(r["sample"] for r in group if r["passed53"] == "0"),
                    )
                )
    return stats


def transfers(rows):
    # Include the original sample 7 once. Repeated plans are kept per source,
    # not treated as independent trials.
    for case in ("4", "8", "bike"):
        for scheme in SCHEMES:
            group = [
                r
                for r in rows
                if r["case"] == case and r["scheme"] == scheme and r["policy"] != "current"
            ]
            inputs = list(map(str, range(7, 9 if case == "bike" else 12)))
            assert len(group) == len(inputs) * (len(inputs) - 1)
            for source in inputs + ["all"]:
                g = [r for r in group if source in ("all", r["plan_sample"])]
                bits = [-log2(float(r["rel_fro"])) for r in g]
                yield dict(
                    case=case,
                    scheme=scheme,
                    source=source,
                    width="|".join(sorted(set(r["p"] or r["b"] for r in g))),
                    passes=sum(int(r["passed53"]) for r in g),
                    trials=len(g),
                    min_bits=f"{min(bits):.4f}",
                    median_bits=f"{median(bits):.4f}",
                    max_bits=f"{max(bits):.4f}",
                    below53="|".join(
                        sorted(f"{r['plan_sample']}>{r['sample']}" for r in g if r["passed53"] == "0")
                    ),
                )


def width_comparisons(rows):
    """Retrospective only: knowing the comparison width requires fresh planning."""
    plans = {(r["case"], r["scheme"], r["sample"]): r for r in rows if r["policy"] == "current"}
    for r in rows:
        if r["case"] not in ("4", "8") or r["policy"] == "current":
            continue
        c, i, s = r["case"], r["scheme"], r["sample"]
        fresh = plans[c, i, s]
        width = "p" if i == "I" else "b"
        yield dict(
            case=c,
            scheme=i,
            source=r["plan_sample"],
            sample=s,
            parameter=width,
            current=fresh[width],
            reused=r[width],
            smaller=int(int(r[width]) < int(fresh[width])),
            current_bits=fresh["bits"],
            reused_bits=r["bits"],
            passed53=r["passed53"],
        )


def differences(rows):
    times = {(r["mode"], int(r["round"])): float(r["whole_ms"]) for r in rows}
    result = []
    for off, on in [
        ("plain", "fuse"),
        ("fuse", "horner"),
        ("horner", "full"),
        ("plain", "full"),
        ("mid", "full"),
        ("res16", "full"),
        ("crt", "full"),
        ("fp64", "full"),
    ]:
        pct = [100 * (1 - times[on, i] / times[off, i]) for i in ROUNDS]
        result.append(
            dict(
                before=off,
                after=on,
                before_median_ms=f"{median(times[off,i] for i in ROUNDS):.4f}",
                after_median_ms=f"{median(times[on,i] for i in ROUNDS):.4f}",
                savings_pct="|".join(f"{x:.4f}" for x in pct),
                median_savings_pct=f"{median(pct):.4f}",
                positive_rounds=sum(v > 0 for v in pct),
            )
        )
    return result


def timing_summary(rows):
    for mode in FLAGS:
        group = [r for r in rows if r["mode"] == mode]
        row = {"mode": mode}
        for col in ("nout", "calls", "compose_calls", "steps"):
            row[col] = group[0][col]
        for col in ("whole_ms", "TFLOPS", "whole_MHz", "slice_ms", "gemm_ms", "compose_ms", "recon_ms"):
            row[col] = f"{median(float(r[col]) for r in group):.4f}"
        row["min_ms"] = min(group, key=lambda r: float(r["whole_ms"]))["whole_ms"]
        row["max_ms"] = max(group, key=lambda r: float(r["whole_ms"]))["whole_ms"]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, help="Check the raw files, including the output and clock tests"
    )
    parser.add_argument(
        "--write", action="store_true", help="Write the checked tables from the raw experiment"
    )
    args = parser.parse_args()
    if args.write and not args.raw:
        parser.error("--write needs --raw")
    paper = read(HERE.parent / "measurements.csv")
    uniform = {(r["scheme"], r["n"]): r for r in paper if r["series"] == "uniform" and r["fmt"] == "bfp8"}
    prior = {
        (r["case"], r["scheme"]): r
        for r in read(HERE.parent / "workloads/results.csv")
        if r["n"] == "3520"
    }
    if args.raw:
        runs = [ablation(args.raw, rep, mode) for rep in ROUNDS for mode in FLAGS]
        trials = list(attempts(args.raw, runs))
        acc = [accuracy(args.raw, *k) for k in conditions()]
        cross = [accuracy(args.raw / "cross", *k) for k in cross_conditions()]
        cpus = [cpu(args.raw, c, s) for c, s, i, p in conditions() if i == "I" and p == "current"]
    else:
        runs, acc, cpus = (read(HERE / name) for name in ("ablation.csv", "accuracy.csv", "cpu.csv"))
        trials = read(HERE / "attempts.csv")
        cross = read(HERE / "cross.csv")
    validate_runs(runs, uniform["II", "14080"])
    validate_attempts(trials, runs)
    validate_samples(acc, cpus, {s: uniform[s, "3520"] for s in SCHEMES}, prior, cross)
    for name, rows in [
        ("ablation", runs),
        ("attempts", trials),
        ("timing", list(timing_summary(runs))),
        ("accuracy", acc),
        ("cross", cross),
        ("cpu", cpus),
        ("effects", differences(runs)),
        ("ranges", summarize(acc)),
        ("transfers", list(transfers(acc + cross))),
        ("widths", list(width_comparisons(acc + cross))),
        ("breakeven", breakeven(prior)),
    ]:
        write_or_check(name + ".csv", rows, args.write)
    print(
        f"PASS: {len(runs)}/{len(trials)} timing runs, {len(acc)+len(cross)} device accuracy tests, {len(cpus)} CPU inputs"
    )
    for policy in ("current", "reuse"):
        for scheme in SCHEMES:
            group = [r for r in acc if r["scheme"] == scheme and r["policy"] == policy]
            print(
                "own or fixed" if policy == "current" else "reuse from sample 7",
                scheme,
                sum(int(r["passed53"]) for r in group),
                "/",
                len(group),
                "reached 53 bits",
            )
    for r in transfers(acc + cross):
        if r["source"] == "all":
            print(
                f"all directions {r['case']} {r['scheme']}: {r['passes']}/{r['trials']} reached 53 bits"
            )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable asserts")
    main()

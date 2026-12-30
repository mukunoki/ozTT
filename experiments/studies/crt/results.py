"""Check paired BFP8 scheme II runs and generate the English CRT figures."""
import argparse
import csv
import io
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check import read
from collect import extract, fields, unique

CASES = [(4096, 4), (4096, 8), (3520, 8), (14080, 4)]


def collect(root):
    sys.path.insert(0, str(root / "run" / "scripts"))
    from lib.logparse import stages_checked
    from lib.oz_logs import timing_reasons

    logs = root / "crt"
    for n, phi in CASES:
        for passes in (1, 2):
            if n == 4096:
                name = f"cal-{phi}-p{passes}.log"
            else:
                stem = f"n{n}-p{passes}"
                name = (logs / f"{stem}.ok").read_text().strip()
                assert re.fullmatch(stem + r"-[123]\.log", name)
            path = logs / name
            raw = path.read_text()
            # The width and moduli are selected automatically. Only the pass count is forced.
            r = extract(path, "auto", "II", "bfp8", n)
            cfg = fields(unique(raw, "CONFIG"))
            assert cfg["gen"] == "ozgen1" and cfg["pass_mode"] == "forced"
            assert cfg["input"] == f"phi:{phi}" and int(cfg["two_pass"]) == passes - 1
            assert cfg["recon1_eps"] == "-70.00" and cfg["recon1_thr"] == "-55.00"
            assert cfg["win_meas"] == "1" and cfg["recon_probe"] == "0"
            row = dict(n=n, phi=phi, seed=cfg["seed"], passes=passes, b=r["b"], s=r["s"], products=r["products"],
                       moduli=re.search(r"\bm=\{([^}]+)\}", raw)[1], pred=cfg["recon1_pred"],
                       rel_fro=r["rel_fro"], bits=r["bits"], chash=r["chash"],
                       log=name, sha256=r["sha256"])
            if n != 4096:
                assert int(re.search(r"temp_mC=(\d+)", raw)[1]) <= 60000
                assert cfg["timing"] == "steady" and cfg["time_whole"] == "1"
                check = fields(unique(raw, "WHOLE-CHECK"))
                assert all(check[k] == "1" for k in ("identical", "filled", "sentinel", "post_timing", "counts"))
                assert check["recon"] == f"{passes}/{passes}"
                assert not timing_reasons(raw, legacy=False, stages=["recon", "whole"])
                times, issues = stages_checked(raw, "II")
                assert not issues, issues
                row.update({k: cfg[k] for k in ("shape", "bw", "panels", "nout", "mid_fold",
                                               "fused_sq", "horner", "residue16", "jsplit_on", "whole_ms")})
                for k in ("slice", "gemm", "compose", "recon"):
                    row[k + "_ms"] = f"{times[k]:.4f}"
                if passes == 2:
                    row["first_ms"], row["second_ms"] = re.search(
                        r"recon pass\s*:\s*([\d.]+) \+ ([\d.]+) ms", raw).groups()
                for stage in ("scale", "slice", "gemm", "recon", "whole"):
                    t, = [fields(line) for line in raw.splitlines() if line.startswith(f"TELEM,stage={stage},")]
                    assert t["board_power_limit"] == "300"
                    row[stage + "_MHz"] = t["aiclk_mean"]
                    row[stage + "_drift_pct"] = t["drift_pct"]
                    if stage in ("recon", "whole"):
                        assert int(t["iters"]) == 3 * (passes if stage == "recon" else 1)
                        row[stage + "_warm_s"] = t["warm_s"]
                if times["compose"] > 0:
                    comp = fields(next(s for s in raw.splitlines() if s.startswith("TELEM,stage=compose,")))
                    row["compose_MHz"] = comp["aiclk_mean"]
                    row["compose_drift_pct"] = comp["drift_pct"]
            yield row


def serialize(rows):
    rows = list(rows)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def report(rows):
    assert len(rows) == len({r["sha256"] for r in rows}) == 2 * len(CASES)
    data = {(int(r["n"]), int(r["phi"]), int(r["passes"])): r for r in rows}
    values = {}
    for n, phi in CASES:
        one, two = (data[n, phi, p] for p in (1, 2))
        for k in ("b", "s", "products", "moduli", "pred", "shape", "bw", "panels",
                  "nout", "mid_fold", "fused_sq", "horner", "residue16"):
            assert one[k] == two[k], (n, phi, k)
        # The input-specific bound replaces the uniform table's K*2^(2b).
        ms = [int(re.match(r"\d+", term)[0]) for term in one["moduli"].split(",")]
        assert len(ms) == int(one["s"])
        assert all(m > 1 and math.gcd(m, math.prod(ms[:i])) == 1 for i, m in enumerate(ms))
        for r in (one, two):
            assert r["seed"] == "7"
            assert re.fullmatch("[0-9a-f]{64}", r["sha256"])
            assert r["bits"] == f"{-math.log2(float(r['rel_fro'])):.2f}"
        if n == 4096:
            # pred = log2(2^-70 R) to two decimals. Estimate eta from excess squared error.
            e1, e2 = (float(r["rel_fro"]) for r in (one, two))
            log_eta = math.log2(math.sqrt(e1**2 - e2**2)) - float(one["pred"]) - 70
            assert math.ceil(log_eta) == -70
            values["CalFour" if phi == 4 else "CalEight"] = f"{-log_eta:.1f}"
            continue
        assert float(one["pred"]) > -55 and float(two["rel_fro"]) <= 2**-53
        assert one["jsplit_on"] == "0" and two["jsplit_on"] == "1"
        assert abs(float(two["first_ms"]) + float(two["second_ms"]) - float(two["recon_ms"])) < .0002
        if n == 3520:
            ref, = [r for r in read("exponent.csv") if r["scheme"] == "II" and
                    r["input"] == "phi:8" and r["series"] == "auto"]
            assert (two["b"], two["s"], two["products"]) == ("72", "14", "40")
            values["SeparateRate"] = f"{2*n**3 / (float(two['whole_ms'])*1e9):.3f}"
            assert float(one["bits"]) < 53 and two["rel_fro"] == ref["rel_fro"]
        else:
            ref, = [r for r in read("series/large.csv") if r["scheme"] == "II"]
            assert two["b"] == ref["width"] and two["rel_fro"] == ref["rel"]
            assert float(one["rel_fro"]) <= 2**-53
            values["LargePred"] = f"{-float(one['pred']):.1f}"
            for suffix, r in (("One", one), ("Two", two)):
                values["Large" + suffix + "Whole"] = f"{float(r['whole_ms']):.0f}"
                values["Large" + suffix + "MHz"] = f"{float(r['whole_MHz']):.0f}"
        assert two["chash"] == ref["chash"] and two["products"] == ref["products"]
        prefix = "Small" if n == 3520 else "Large"
        assert one["recon_MHz"] == two["recon_MHz"]
        values[prefix + "Clock"] = f"{float(one['recon_MHz']):.0f}"
        precision = 2 if n == 3520 else 1
        for part in ("first", "second"):
            values[prefix + part.title()] = f"{float(two[part + '_ms']):.{precision}f}"
        for r, suffix in ((one, "One"), (two, "Two")):
            for stage in ("recon", "whole"):
                assert float(r[stage + "_warm_s"]) >= 10 and abs(float(r[stage + "_drift_pct"])) <= 2
                assert 0 < float(r[stage + "_MHz"]) <= 1350 and float(r[stage + "_ms"]) > 0
            key = prefix + suffix
            values[key + "Bits"] = r["bits"]
            values[key + "Ms"] = f"{float(r['recon_ms']):.{precision}f}"
    from crt.joint.results import report as joint_report
    values.update(joint_report())
    return "".join(r"\newcommand{\Crt%s}{%s}" % item + "\n" for item in values.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    csv_path, tex_path = HERE / "pairs.csv", HERE / "values.tex"
    content = serialize(collect(args.logs)) if args.logs else csv_path.read_text()
    tex = report(list(csv.DictReader(io.StringIO(content))))
    if args.write:
        csv_path.write_text(content)
        tex_path.write_text(tex)
    else:
        assert csv_path.read_text() == content and tex_path.read_text() == tex
    print("CRT: matched plans, calibration, accuracy and reconstruction timings verified.")

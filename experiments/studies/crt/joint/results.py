"""Check the two-sum, single-read BFP8_b trials against the two-pass outputs."""
import csv
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
sys.path.insert(0, str(DATA.parent / "scripts"))
from lib.oz_logs import timing_reasons

CASES = [("std", 3520, 8), ("ext", 3520, 8), ("std", 14080, 4), ("ext", 14080, 8)]
TAGS = ("start_mC=", "moduli:", "JOINT_CRT,", "WHOLE-CHECK,", "RESULT,", "CONFIG,", "TELEM,", "  compose", "WARMUP,")


def read(path):
    with (DATA / path).open() as f:
        return list(csv.DictReader(f))


def line(raw, tag):
    (s,) = (s for s in raw.splitlines() if s.startswith(tag))
    return s


def fields(raw, tag):
    return dict(item.split("=", 1) for item in line(raw, tag).split(",") if "=" in item)


def moduli(raw):
    return re.search(r" m=\{([^}]+)\}", line(raw, "moduli:"))[1]


def check(raw, case):
    kind, n, phi = case
    assert 0 < int(line(raw, "start_mC=").split("=")[1]) <= 60000
    cfg = fields(raw, "CONFIG,ozaki2_full,")
    assert (cfg["scheme"], cfg["fmt"], cfg["seed"], cfg["input"]) == ("II", "bfp8", "7", f"phi:{phi}")
    assert (cfg["joint_crt"], cfg["two_pass"], cfg["residue16"], cfg["nof64"]) == ("1", "0", "1", "0")
    bands = 2 if kind == "ext" and n == 14080 else 1
    assert int(cfg["bands"]) == bands
    status = fields(raw, "WHOLE-CHECK,")
    assert all(status[k] == "1" for k in ("identical", "filled", "sentinel", "post_timing", "counts"))
    assert status["steps"] == status["expected"] and status["recon"] == f"{bands}/{bands}"
    result = line(raw, "RESULT,ozaki2_full,").split(",")
    assert result[2:8] == [str(n)] * 3 + [cfg["b"], cfg["s"], cfg["ngemm"]]
    if kind == "std":
        (ref,) = (r for r in read("crt/pairs.csv") if r["n"] == str(n) and r["passes"] == "2")
        for key in ("b", "s", "shape", "bw", "panels", "nout", "mid_fold", "fused_sq", "horner", "jsplit_on"):
            assert cfg[key] == ref[key], (key, cfg[key], ref[key])
        assert moduli(raw) == ref["moduli"]
        grid = "64,fragments=5+3"
    else:
        (ref,) = (r for r in read("practical/wide/results.csv")
                  if r["n"] == str(n) and r["driver"] == "norm" and r["mode"] == "steady")
        records = json.loads(gzip.decompress((DATA / "practical/wide/logs.json.gz").read_bytes()))
        assert cfg["b"] == ref["width"] == "120" and cfg["s"] == ref["moduli"]
        assert moduli(raw) == moduli(records[ref["log"]])
        control = fields(records[ref["log"]], "CONFIG,")
        for key in ("bands", "shape", "bw", "panels", "nout", "mid_fold", "fused_sq", "horner", "jsplit_on"):
            assert cfg[key] == control[key], (key, cfg[key], control[key])
        grid = "68,fragments=5+5"
    assert line(raw, "JOINT_CRT,") == "JOINT_CRT,reads=1,sums=2,grid=" + grid
    assert ref["phi"] == str(phi) and ref["seed"] == cfg["seed"]
    assert cfg["ngemm"] == ref["products"] and cfg["chash"] == ref["chash"]
    issues = timing_reasons(raw, legacy=False, stages=["recon", "whole"])
    for stage in ("recon", "whole"):
        tel = fields(raw, f"TELEM,stage={stage},")
        count = bands if stage == "recon" else 1
        assert int(tel["iters"]) == 3 * count and int(tel["calls"]) == count
        assert tel["board_power_limit"] == "300"
        if not float(tel["warm_s"]) >= 10:
            issues.append(stage + " warm-up")
    return issues, float(result[-1]), float(cfg["whole_ms"]), cfg["chash"]


def report(records=None):
    archived = records is None
    if archived:
        records = json.loads(gzip.decompress((HERE / "logs.json.gz").read_bytes()))
    result = {}
    for case in CASES:
        kind, n, phi = case
        label = f"{kind}-{n}"
        attempts = records[label]
        for idx, raw in enumerate(attempts):
            issues, recon, whole, chash = check(raw, case)
            assert bool(issues) == (idx < len(attempts) - 1), (case, issues)
        assert 1 <= len(attempts) <= 3 and 0 < recon < whole
        print(f"{label} phi={phi}  recon {recon:.4f} ms  whole {whole:.4f} ms  hash {chash}")
        if kind == "std":
            (ref,) = (r for r in read("crt/pairs.csv") if r["n"] == str(n) and r["passes"] == "2")
            if archived:
                assert fields(raw, "TELEM,stage=recon,")["aiclk_mean"] == ref["recon_MHz"]
                saving = 100 * (1 - recon / float(ref["recon_ms"]))
                assert round(saving) == 7, "Update the text discussing Table III(b)"
            if n == 3520:
                result["JointSmallMs"] = f"{recon:.2f}"
                result["JointRate"] = f"{2*n**3 / (whole*1e9):.3f}"
            else:
                result["JointLargeMs"] = f"{recon:.1f}"
    assert set(records) == {f"{kind}-{n}" for kind, n, _ in CASES}
    return result


if __name__ == "__main__":
    report()

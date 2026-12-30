"""Extract accepted runs from a measurement directory."""
import argparse
import csv
import hashlib
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Verification requires Python without -O or PYTHONOPTIMIZE")


def fields(line):
    return dict(kv.split("=", 1) for kv in line.split(",") if "=" in kv)


def unique(raw, tag):
    line, = [line for line in raw.splitlines() if line.startswith(tag + ",")]
    return line


def extract(path, series, scheme, fmt, n, verified=True, *, expected_knobs="none"):
    from lib.logparse import result_raw_rows, stages_checked
    from lib.oz_logs import timing_reasons

    raw = path.read_text(encoding="utf-8")
    cfg = fields(unique(raw, "CONFIG"))
    tag = "ozaki_full" if scheme == "I" else "ozaki2_full"
    result, = result_raw_rows(raw, tag)
    assert [int(result[k]) for k in ("M", "N", "K")] == [n, n, n], path
    assert (cfg["scheme"], cfg["fmt"], cfg["seed"]) == (scheme, fmt, "7"), path
    assert cfg["verified"] == str(int(verified)) and cfg["probe"] == "none", path
    assert cfg["gemm_probe"] == "none" and cfg["knobs"] == expected_knobs, path
    assert unique(raw, "VERIFY") == f"VERIFY,{tag}," + ("pass" if verified else "skipped")
    rec = dict(series=series, scheme=scheme, fmt=fmt, n=n, input=cfg["input"])
    for k in ("p", "radix", "b", "s", "two_pass"):
        rec[k] = cfg.get(k, "")
    rec["products"] = cfg["npairs" if scheme == "I" else "ngemm"]
    assert rec["products"] == result["npairs" if scheme == "I" else "ngemm"]
    rec["chash"] = cfg["chash"]
    rec["rel_fro"] = rec["bits"] = ""
    if verified:
        ck = fields(unique(raw, "CHECKSUM"))
        assert ck["chash"] == cfg["chash"] and "[ref=Dot2]" in raw
        rec["rel_fro"] = ck["rel_fro"]
        rec["bits"] = f"{-math.log2(float(ck['rel_fro'])):.2f}"
        assert rec["bits"] == result["bits"], path
    rec["log"] = path.name
    rec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if series in ("fixed", "auto"):
        assert cfg["input"].startswith("phi:") and cfg["min_bits"] == "1", path
        key = "p" if scheme == "I" else "b"
        assert cfg["auto_" + key] == (cfg[key] if series == "auto" else "0")
        return rec

    assert cfg["input"] == "uniform" and cfg["time_whole"] == "1"
    assert cfg["timing"] == "steady" and cfg["min_bits"] == "53"
    assert cfg["dev_grid"] == cfg["gemm_grid"] == "11x10"
    check = fields(unique(raw, "WHOLE-CHECK"))
    assert all(check[k] == "1" for k in ("filled", "identical", "sentinel", "post_timing", "counts"))
    assert int(check["steps"]) == int(check["expected"]) > 0
    stages, issues = stages_checked(raw, scheme)
    assert not issues and stages, (path, issues)
    # 全工程に RESULT の段別時間を流用しない．II の RESULT の GEMM 欄は独立合成を含む．
    for key in ("slice", "gemm", "compose", "recon"):
        rec[key + "_ms"] = f"{stages[key]:.4f}"
    rec["whole_ms"] = cfg["whole_ms"]
    for key in ("bw", "shape", "bands", "fidelity", "nout", "mid_fold", "fused_sq", "horner", "residue16"):
        rec[key] = cfg.get(key, "")
    rec["gemm_calls"] = check["gemm"].split("/")[0]
    rec["steps"] = check["steps"]
    rec["moduli"] = ""
    if scheme == "II":
        rec["moduli"] = re.search(r"\bm=\{([^}]+)\}", raw)[1]
    telem = [fields(x) for x in raw.splitlines() if x.startswith("TELEM,")]
    whole, = [r for r in telem if r["stage"] == "whole"]
    gemm, = [r for r in telem if r["stage"] == "gemm"]
    assert whole["iters"] == "3" and float(whole["warm_s"]) >= 10
    rec.update(warm_s=whole["warm_s"], drift_pct=whole["drift_pct"], whole_MHz=whole["aiclk_mean"],
               gemm_MHz=gemm["aiclk_mean"])
    required = ["whole", "gemm"] if n == 14080 else ["whole"]
    issues = timing_reasons(raw, legacy=False, stages=required)
    assert not issues, (path, issues)
    rec["all_stable"] = int(not timing_reasons(raw, legacy=False))
    return rec


def save(name, rows):
    with name.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def uniform_logs(folder):
    # A reused snapshot can also contain markers from the workload sweep.
    # Select exactly one attempt for every expected format and size.
    from check import FORMATS, SIZES

    for scheme in ("I", "II"):
        for fmt in sorted(FORMATS):
            for n in sorted(SIZES, key=str):
                stem = f"{scheme}-{fmt}-{n}"
                marker = folder / (stem + ".ok")
                log = marker.read_text().strip()
                if log not in {f"{stem}-{i}.log" for i in (1, 2, 3)}:
                    raise ValueError(f"{marker}: invalid attempt {log!r}")
                yield folder / log, scheme, fmt, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="directory for the two CSV files (default: DIRECTORY/rebuilt)")
    args = parser.parse_args()
    folder = args.directory / "log"
    sys.path.insert(0, str(HERE.parent / "scripts"))
    rows = [extract(log, "uniform", scheme, fmt, n) for log, scheme, fmt, n in uniform_logs(folder)]
    for idx in range(1, 4):
        rows.append(extract(folder / f"repeat-{idx}.log", "repeat", "II", "bfp8", 14080, idx == 3))
    acc = []
    expected = {f"phi-{phi}-{scheme}-{mode}.log" for phi in ("0.5", "1", "2", "4", "8")
                for scheme in ("I", "II") for mode in ("fixed", "auto")}
    for name in sorted(expected):
        log = folder / name
        _, phi, scheme, mode = log.stem.split("-")
        row = extract(log, mode, scheme, "bfp8", 3520)
        assert float(row["input"].split(":")[1]) == float(phi)
        acc.append(row)
    args.output = args.output or args.directory / "rebuilt"
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "measurements.csv", rows)
    save(args.output / "exponent.csv", acc)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("検査には assert が必要です．Python の最適化を無効にしてください．")
    main()

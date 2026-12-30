"""Check the BFP8_b dot-product boundary and scheme II reductions with integer references."""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile

CASES = ((14080, "maxodd"), (16384, "maxodd"), (16384, "rand"),
         (16384, "maxcancel"), (16416, "maxodd"))
BINARY = "src/build/gemm_exact_check"
RECORD = Path(__file__).with_name("boundary.txt")
MODULI = "4096,3721,3481,3249,3025,2809,2209,1849,49,41,37,31,29,23"
FOLDS = ((14080, "square61", "0.7500000000001075"),
         (14080, "square64", "0.7500000000001119"),
         (8160, "before", ""), (8192, "after", ""),
         (14080, "odd61", "0.7500000000001075"))


def command_for(k, name, value=None):
    if value is None:
        return f"{BINARY} 64 64 {k} bfp8 {name} 0 1"
    setting = f"OZ_CONST={value}" if value else ""
    binary = "odd_bfp8" if name == "odd61" else "src/build/ozaki2_bfp8"
    return (f"env OZ2_CHECK_CONCAT=1 OZ2_MODULI={MODULI} {setting} "
            f"{binary} 64 64 {k} 24 1 1").replace("  ", " ")


def summarize(directory, run=False):
    for case in (*CASES, *FOLDS):
        k, name = case[:2]
        command = command_for(*case)
        # Store a stable binary name in the record and the actual command in the log.
        local = command.replace(" odd_bfp8 ", f" {directory}/odd_bfp8 ")
        path = directory / f"{k}-{name}.log"
        if run:
            with path.open("x") as log:
                print(local, file=log, flush=True)
                rc = subprocess.run(["bash", "scripts/run.sh", local],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
                print(f"EXIT,rc={rc}", file=log)
        lines = path.read_text().splitlines()
        assert " ".join(lines[0].split()) == local
        yield command
        for prefix in (("EXACT-CHECK ",) if case in CASES else (
                "CONCAT-CHECK m=4096 ", "CONCAT-CHECK m=3721 ",
                "CONCAT-RESIDUE total ", "CONCAT-CHECK total ", "CRT-CHECK ")):
            (result,) = [s for s in lines if s.startswith(prefix)]
            yield result
        yield lines[-1]


def verify(path=RECORD):
    lines = path.read_text().splitlines()
    assert len(lines) == 3 * len(CASES) + 7 * len(FOLDS)
    for i, (k, pattern) in enumerate(CASES):
        command, result, status = lines[3*i:3*i+3]
        assert command == command_for(k, pattern)
        assert result.startswith("EXACT-CHECK ")
        outside = k * 32**2 > 2**24
        count = 8192 if outside else 0  # two 64 x 64 outputs
        fields = result.split()
        for field in ("fmt=bfp8", f"pat={pattern}", "mode=plain", "M=64", "N=64",
                      f"K={k}", "seed=1", "runs=2", "unwritten=0", "overwritten=0",
                      "nonnumeric=0", f"mismatches={count}/8192", f"numeric={count}",
                      f"maxdiff={int(outside)}"):
            assert field in fields, (command, field)
        if pattern == "maxodd":
            expected = (k - 1) * 32**2 + 31**2
            assert (expected > 2**24) == outside and expected % 2 == 1
            assert f"peak|out|={expected}" in fields and "oddsum=ok" in fields
        assert fields[-1] == ("FAIL" if outside else "PASS")
        assert status == f"EXIT,rc={int(outside)}"
    start = 3 * len(CASES)
    for case in FOLDS:
        k, name, value = case
        command, even, odd, residues, products, crt, status = lines[start:start+7]
        start += 7
        assert command == command_for(*case) and status == "EXIT,rc=0"
        for q, line in ((64, even), (61, odd)):
            assert line.startswith(f"CONCAT-CHECK m={q*q} ") and f"K={k}" in line.split()
            fold = 2 * k * (q // 2) * ((q + 1) // 2) + q*q > 2**24
            assert f"mid_fold={int(fold)}" in line.split() and "mismatches=0/" in line
        assert residues == ("CONCAT-RESIDUE total moduli=14 elements=57344 "
                            "integer-failures=0 mismatches=0 PASS")
        assert products.startswith("CONCAT-CHECK total outputs=15 elements=61440 ")
        assert products.endswith(" mismatches=0 PASS")
        assert crt.startswith("CRT-CHECK elements=4096 ") and crt.endswith(" mismatches=0 PASS")
        if name == "square61":
            digit = int(float(value) * 2**54) % 61**2
            assert digit == 30 + 61*30
            peak = int(re.search(r"peak\|D\|=(\d+)", odd)[1])
            assert 2 * k * 30**2 == 25344000
            assert (k * digit**2 + 1860) % 3721 - 1860 == -201 and peak == 201
        if name == "odd61":
            x = float(value)
            a, b, c = [int((x + h * 2**-54) * 2**54) % 3721 for h in (3720, 3660, 0)]
            assert (a, b, c) == (29 + 61*30, 30 + 61*29, 30 + 61*30)
            ll = (k-1)*900 + 29*30
            cross = (2*k-1)*900 + 29**2
            rounded = int(struct.unpack("f", struct.pack("f", cross))[0])
            assert (cross, rounded) == (25343941, 25343940)
            def center(t):
                return (t + 1860) % 3721 - 1860
            assert center((k-1)*c*c + a*b) == center(ll + 61*cross) == -109
            assert center(ll + 61*rounded) == -170
            assert "peak|D|=109" in odd.split()
        if name == "square64":
            assert int(float(value) * 2**54) % 4096 == -32 + 64*32
            assert f"peak|D|={k*32**2}" in even.split()
    print("Verified 5 BFP8_b scheme II residue checks on 14 moduli.")
    print("Verified 5 BFP8_b INT64 comparisons including the expected out-of-range failure.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="measure again on the p150a")
    args = parser.parse_args()
    if args.run:
        Path("generated").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="boundary.", dir="generated"))
        print(out, flush=True)
        subprocess.run(["bash", "studies/practical/drivers.sh", str(out), "odd"], check=True)
        record = out / RECORD.name
        record.write_text("\n".join(summarize(out, run=True)) + "\n")
        verify(record)
    else:
        verify()

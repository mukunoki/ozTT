#!/usr/bin/env python3
"""Generate separate instrumented drivers. No edits to src/ or the original executables."""

import argparse
import csv
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def inputs(root):
    data = root / "bike.zip"
    if not data.exists():
        with urllib.request.urlopen(URL, timeout=60) as r:
            data.write_bytes(r.read())
    if hashlib.sha256(data.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected Bike Sharing archive")
    with zipfile.ZipFile(data) as archive:
        rows = csv.DictReader(io.StringIO(archive.read("hour.csv").decode("ascii")))
        values = [(int(r["casual"]), int(r["registered"])) for r in rows]
    if len(values) < 7039:
        raise ValueError("not enough observations")
    (root / "bike.txt").write_text("".join(f"{a} {b}\n" for a, b in values[:7039]))


def driver(root, i):
    source = (root / f"src/ozaki{i}/ozaki{i}_main.cpp").read_text()
    needle = '#include "common/host_eval.hpp"'
    if source.count(needle) != 1 or source.count("oz_eval::gen_operands(") != 1:
        raise RuntimeError("unexpected driver inputs")
    source = source.replace(needle, '#include "inputs.hpp"').replace(
        "oz_eval::gen_operands(", "paper_operands("
    )
    if i == 1:
        # The production driver opens the device before prepare_operands.
        anchor = "RunCfg c = parse_run_config(argc, argv);"
        if source.count(anchor) != 1:
            raise RuntimeError("unexpected scheme I entry point")
        source = source.replace(
            anchor,
            anchor + """
    if (std::getenv("PAPER_PLAN_ONLY")) {
        prepare_operands(c);
        return 2;  // auto mode required
    }
""",
        )
        statement = (
            "c.p = oz_fp64_p(op.A, op.Bm, c.M, c.N, c.K, c.radix, c.dmax, c.nshift, c.ceil_mode());"
        )
        setup, result = "", 'printf("PLAN,p=%u\\n", (unsigned)c.p);'
    else:
        statement = "if (!choose_moduli_and_width(r, kn, A, B)) return 2;"
        setup = "const Oz2Plan initial = r;"
        result = 'printf("PLAN,b=%u,s=%u,two_pass=%d\\n",r.b,r.S,(int)r.two_pass);'
    reset = "" if i == 1 else "static_cast<Oz2Plan&>(r) = initial;"
    if source.count(statement) != 1:
        raise RuntimeError("unexpected driver plan")
    fragment = (
        """
        if (std::getenv("PAPER_PLAN_ONLY")) {
            SETUP
            for (int j=0; j<4; ++j) {
                RESET
                auto start = std::chrono::steady_clock::now();
                STATEMENT
                double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                RESULT
                printf("HOST,iter=%d,ms=%.6f\\n",j,ms);
            }
            std::exit(0);
        }
        STATEMENT""".replace("SETUP", setup)
        .replace("RESET", reset)
        .replace("STATEMENT", statement)
        .replace("RESULT", result)
    )
    (root / f"driver{i}.cpp").write_text(source.replace(statement, fragment))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument(
        "--structured-only",
        action="store_true",
        help="recreate the first driver before the positive case was added",
    )
    args = parser.parse_args()
    root = args.run.resolve()
    inputs(root)
    header = (HERE / "inputs.hpp").read_text()
    if args.structured_only:
        start = header.index('    } else if (name=="positive")')
        end = header.index('    } else if (name=="cancel")', start)
        header = header[:start] + header[end:]
    (root / "inputs.hpp").write_text(header)
    if not args.inputs_only:
        for i in (1, 2):
            driver(root, i)


if __name__ == "__main__":
    main()

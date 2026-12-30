"""Generate accuracy-only drivers in a private copy of the paper snapshot.

Only host input generation and the choice of input used for planning differ
from the production drivers. No device sources are patched.
"""

import csv
import hashlib
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "workloads"
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def replace(text, needle, change):
    if text.count(needle) != 1:
        raise ValueError(f"Expected one occurrence of {needle}")
    return text.replace(needle, change)


def make_inputs(run):
    data = run.parent / "bike.zip"
    if not data.exists():
        with urllib.request.urlopen(URL, timeout=60) as stream:
            data.write_bytes(stream.read())
    if hashlib.sha256(data.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected UCI archive")
    with zipfile.ZipFile(data) as archive:
        rows = csv.DictReader(io.StringIO(archive.read("hour.csv").decode("ascii")))
        values = [f"{int(r['casual'])} {int(r['registered'])}\n" for r in rows]
    for block in (0, 1):
        section = values[block * 7039 : (block + 1) * 7039]
        if len(section) != 7039:
            raise ValueError("short UCI series")
        (run / f"bike{block}.txt").write_text("".join(section))

    h = (WORK / "inputs.hpp").read_text()
    h = replace(
        h,
        "inline void paper_operands",
        r"""
inline unsigned paper_seed() {
    const char* s = std::getenv("PAPER_SEED");
    if (!s) throw std::invalid_argument("missing PAPER_SEED");
    return std::stoul(s);
}
inline bool reuse() { return std::getenv("PAPER_REUSE") != nullptr; }
inline unsigned plan_seed() { return reuse() ? 7u : paper_seed(); }
inline void paper_operands""",
    )
    h = replace(h, "uint32_t n) {", "uint32_t n, unsigned sample) {")
    h = replace(h, 'in("bike.txt");', 'in(sample==7 ? "bike0.txt" : "bike1.txt");')
    gen = "oz_eval::gen_operands(A,B,n,n,n);"
    if h.count(gen) != 3 or h.count("oz_eval::gen_operands(") != 3:
        raise ValueError("unexpected number or shape of random input calls")
    h = h.replace(gen, "oz_eval::gen_operands(A,B,n,n,n,sample);")
    h = replace(h, 'std::printf("OPERANDS,', 'std::printf("OPERANDS,sample=%u,')
    h = replace(h, "name.c_str(),n,", "sample,name.c_str(),n,")
    if "--cross" in sys.argv:
        # A separate host binary, leaving the first series reproducible.
        h = replace(
            h,
            "reuse() ? 7u : paper_seed()",
            'reuse() ? std::stoul(std::getenv("PAPER_REUSE")) : paper_seed()',
        )
    (run / "samples.hpp").write_text(h)


def driver(run, i):
    source = (run / f"src/ozaki{i}/ozaki{i}_main.cpp").read_text()
    source = replace(source, '#include "common/host_eval.hpp"', '#include "samples.hpp"')
    if i == 1:
        operands = "op.A, op.Bm, c.M, c.K, c.N"
        # Dot2 must always see the evaluation matrices, even with a frozen plan.
        ref = "if (op.verify) oz_eval::reference_gemm(op.A, op.Bm, c.M, c.K, c.N, op.Chi, op.Clo);"
        source = replace(source, ref, "")
        end_plan = "    return op;"
        after = ref + "\n    return op;"
        flag, ms = "dg.time_whole", "t.whole"
    else:
        operands = "A, B, r.M, r.K, r.N"
        end_plan = "    if (!choose_moduli_and_width(r, kn, A, B)) return 2;"
        after = ""
        flag, ms = "dg.whole", "r.twhole"

    source = replace(
        source, f"oz_eval::gen_operands({operands});", f"paper_operands({operands}, plan_seed());"
    )
    prefix = "" if i == 1 else end_plan + "\n"
    source = replace(
        source,
        end_plan,
        prefix + f"    if (reuse()) paper_operands({operands}, paper_seed());\n    " + after,
    )
    source = replace(
        source,
        f"oz_drv::add_input_whole_timing(cfg, {flag}, {ms} * 1e3);",
        f'cfg.raw(oz_eval::input_desc(paper_seed())).kv("plan_sample",plan_seed())'
        f'.flag("time_whole", {flag}).num("whole_ms", "%.4f", {ms} * 1e3).raw(oz_eval::timing_desc());',
    )
    (run / f"sample{i}.cpp").write_text(source)


if __name__ == "__main__":
    snapshot = Path(sys.argv[1]).resolve()
    make_inputs(snapshot)
    for scheme in (1, 2):
        driver(snapshot, scheme)

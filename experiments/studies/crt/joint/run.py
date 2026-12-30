"""Run the four cases under scripts/run.sh and save the audited log lines locally."""
import gzip
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from results import CASES, TAGS, check, report

runner = Path(__file__).resolve().parents[2] / "run_device.sh"
out = Path(sys.argv[1]).resolve().relative_to(Path.cwd())
assert out.parts[0] == "generated"
records = {}
for case in CASES:
    kind, n, phi = case
    options = ["OZ_TIME_WHOLE=1", "OZ_TIMING=steady", "OZ_NOVERIFY=1", f"OZ_PHI={phi}",
               "OZ2_FP64=1", "OZ2_PASSES=2"]
    if kind == "ext":
        options.append("OZ2_B=120")
    cmd = shlex.join(["env", *options, str(out / f"{kind}_bfp8"), *([str(n)] * 3), "24", "1", "3"])
    label = f"{kind}-{n}"
    records[label] = []
    for attempt in range(3):
        log = out / f"{label}.{attempt}.log"
        print(time.ctime(), log, flush=True)
        with log.open("x") as stream:
            subprocess.run(["bash", runner, "joint", cmd], stdout=stream, stderr=subprocess.STDOUT, check=True)
        raw = "".join(s for s in log.read_text().splitlines(keepends=True) if s.startswith(TAGS))
        records[label].append(raw)
        issues, *_ = check(raw, case)
        if not issues:
            break
        print(issues, flush=True)
    else:
        raise RuntimeError(f"{label} failed timing checks")
report(records)
with (out / "logs.json.gz").open("xb") as f:
    f.write(gzip.compress(json.dumps(records, sort_keys=True).encode(), mtime=0))

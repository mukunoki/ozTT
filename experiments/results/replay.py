"""Recreate both primary CSV files from the exact, content-addressed device logs."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "studies"
TABLES = ("measurements.csv", "exponent.csv")


def replay(snapshot):
    with gzip.open(HERE / "logs.json.gz", "rt", encoding="utf-8") as stream:
        records = json.load(stream)
    folder = snapshot / "log"
    folder.mkdir()
    used = set()
    for name in TABLES:
        with (EXP / name).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row["log"]
                if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.log", key) or key in used:
                    raise ValueError(f"Invalid or repeated log name: {key}")
                raw = records[key].encode("utf-8")
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError(f"Unexpected SHA-256: {key}")
                used.add(key)
                (folder / key).write_bytes(raw)
                if row["series"] == "uniform":
                    stem = "-".join(row[k] for k in ("scheme", "fmt", "n"))
                    with (folder / (stem + ".ok")).open("x") as f:
                        print(key, file=f)
    if len(used) != 71 or used != records.keys():
        raise ValueError("Expected exactly 71 distinct input logs")
    subprocess.run([sys.executable, "-B", EXP / "collect.py", snapshot], check=True)
    for name in TABLES:
        if (EXP / name).read_bytes() != (snapshot / "rebuilt" / name).read_bytes():
            raise ValueError(f"CSV differs from logs: {name}")
    print("Replayed 71 logs. Both primary CSV files match byte for byte.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        replay(Path(tmp))

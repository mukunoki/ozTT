"""Checks shared by the full-output experiments and their log readers."""

import subprocess

if not __debug__:
    raise RuntimeError("Verification requires Python without -O or PYTHONOPTIMIZE")


def check_build():
    subprocess.run(
        [
            "sha256sum",
            "--check",
            "--status",
            "results/src.sha256",
            "generated/binaries.sha256",
        ],
        check=True,
    )


def record(text, key):
    rows = [line for line in text.splitlines() if line.startswith(key)]
    if len(rows) != 1:
        raise ValueError(f"expected one {key} record, found {len(rows)}")
    fields = {}
    for token in rows[0].split(","):
        name, sep, value = token.partition("=")
        if sep:
            if name in fields:
                raise ValueError(f"duplicate {name} in {key}")
            fields[name] = value
    return fields


def check_config(text, *, seed, phi, scheme, width, timing, fmt="bfp8", passes=0, archived=False):
    cfg = record(text, "CONFIG,")
    fields = {
        "fmt": fmt,
        "scheme": scheme,
        "verified": "1",
        "input": "uniform" if int(phi) == 0 else f"phi:{phi}",
        "p" if scheme == "I" else "b": str(width),
        "timing": "steady" if timing else "cold",
        "time_whole": str(int(timing)),
    }
    if scheme == "II":
        fields["two_pass"] = str(int(int(passes) == 2))
    # Published pre-fix CONFIG rows printed the default seed. The archived
    # runs also carry the independent checker seed and operand hashes.
    if not (archived and cfg.get("seed") == "7"):
        fields["seed"] = str(seed)
    for key, value in fields.items():
        if cfg.get(key) != value:
            raise ValueError(f"expected CONFIG {key}={value}, got {cfg.get(key)}")
    return cfg

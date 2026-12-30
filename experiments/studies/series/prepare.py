"""Build a complete-pair time series and expose replay of the unmodified device jobs."""

import csv
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

url = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
z = Path("../power.zip")
if not z.exists():
    with urllib.request.urlopen(url, timeout=120) as r:
        z.write_bytes(r.read())
if (
    hashlib.sha256(z.read_bytes()).hexdigest()
    != "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
):
    raise ValueError("unexpected power archive")
with zipfile.ZipFile(z) as f, f.open("household_power_consumption.txt") as data:
    rows = csv.DictReader(io.TextIOWrapper(data, encoding="ascii"), delimiter=";")
    with open("power.txt", "w") as out:
        count = 0
        for i, row in enumerate(rows, 1):
            x, y = row["Global_active_power"], row["Voltage"]
            if x in ("?", "") or y in ("?", ""):
                continue
            print(x, y, file=out)
            count += 1
            if count == 5 * 7039:
                print("records", i, "retained", count)
                break
        if count != 5 * 7039:
            raise ValueError("short power series")

# Keep the exact same queue/dispatch order as Oz2Whole::time. The caller owns
# synchronization and wall-time measurement so each job is executed just once.
h = Path("src/ozaki2/ozaki2_whole.hpp").read_text()
assert h.count("private:") == 1 and "for (auto& f : steps_) f();" in h
Path("series_whole.hpp").write_text(
    h.replace(
        "private:",
        """    void once() {
        for (auto& f : steps_) f();
    }
private:""",
    )
)
driver = Path("src/ozaki2/ozaki2_main.cpp").read_text()
anchor = '#include "ozaki2/ozaki2_whole.hpp"'
assert driver.count(anchor) == 1 and driver.count("int main(") == 1
Path("series_driver.hpp").write_text(
    driver.replace(anchor, '#include "series_whole.hpp"').replace(
        "int main(", "int unused_driver_main("
    )
)

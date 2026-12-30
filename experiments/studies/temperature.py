"""Read the sole Blackhole sensor. Record the sample that passed the thermal gate."""

from pathlib import Path
import argparse
import time


def temperature(*, steady=True, timeout=600, hwmon=Path("/sys/class/hwmon")):
    sensors = [p.parent for p in hwmon.glob("*/name") if p.read_text().strip() == "blackhole"]
    if len(sensors) != 1:
        raise RuntimeError(f"expected one Blackhole temperature monitor, found {len(sensors)}")
    (hw,) = sensors
    deadline = time.monotonic() + timeout
    while True:
        temp = int((hw / "temp1_input").read_text())
        if temp <= 0:
            raise RuntimeError(f"invalid Blackhole temperature: {temp} mC")
        if not steady or temp <= 60000:
            return hw, temp
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Blackhole did not cool to 60 C in {timeout}s ({temp} mC)")
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stamp", nargs="?", choices=["retune-cold", "retune-steady"])
    args = parser.parse_args()
    hw, temp = temperature(steady=args.stamp != "retune-cold")
    if args.stamp:
        print(f"START,temp_mC={temp},power_uW={(hw / 'power1_max').read_text().strip()}")
    else:
        print(temp)

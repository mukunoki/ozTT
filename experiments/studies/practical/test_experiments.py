"""Device-free regression tests for the p150a measurement pipeline."""

import gzip
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
sys.path.insert(0, str(HERE / "wide/retune"))
from device import GROUPS, save_output, verify_log
from evidence import check_config, record
from results import audit, manuscript
from temperature import temperature
from watch import wait_for


class Experiments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def test_saved_results_and_distinct_plans(self):
        path = HERE / "wide/retune"
        with gzip.open(path / "logs.json.gz", "rt") as f:
            logs = json.load(f)
        rows = audit(logs, archived=True)
        self.assertEqual(len(rows), 66)
        self.assertEqual(manuscript(rows), (path / "values.tex").read_text())
        self.assertEqual(len({(n, phi, seed) for n, phi, seed, _ in GROUPS}), len(GROUPS))
        self.assertEqual(set(GROUPS[0][3]), set(GROUPS[2][3]))

    def test_wrong_seed_width_or_driver(self):
        log = self.d / "test.log"
        text = (
            "START,temp_mC=50000\nenv PRACTICAL_SEED=31 bin/raised_bfp8 14080 14080 14080 24 1 1\n"
            "CONFIG,fmt=bfp8,scheme=II,b=112,two_pass=1,verified=1,seed=31,input=phi:8,"
            "timing=cold,time_whole=0,chash=ab\nCHECKSUM,chash=ab\nCOMPLETE\n"
        )
        args = log, 14080, 8, 31, "raised", 112
        log.write_text(text)
        verify_log(*args)
        for bad in ("b=81", "seed=7", "seed=32", "b=112,b=81"):
            log.write_text(text.replace("seed=31" if bad.startswith("seed") else "b=112", bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_log(*args)
        log.write_text(text.replace("raised_bfp8", "norm_bfp8"))
        with self.assertRaises(ValueError):
            verify_log(*args)
        with self.assertRaises(ValueError):
            record("CONFIG,b=81\nCONFIG,b=112\n", "CONFIG,")
        with self.assertRaises(ValueError):
            check_config(text, seed=32, phi=8, scheme="II", width=112, timing=False, passes=2)

    def test_dump_layout(self):
        # The first C word starts at byte 24 even when a read-ahead buffer
        # would normally advance the descriptor to the next filesystem block.
        n = 32
        log, src, dst = (self.d / p for p in ("test.log", "dump", "C"))
        log.write_text(f"Test Passed\nDUMP,path={src},M=32,N=32,K=32\n")
        data = struct.pack("<1024d", *range(n * n))
        payload = data + bytes(8 * (2 * n * n + 2 * n))
        for dim in (31, 32):
            hdr = struct.pack("<8s4I", b"OZDUMP1\0", n, dim, n, 0)
            src.write_bytes(hdr + payload[:-1] if dim == n else hdr + payload)
            with self.assertRaises(RuntimeError):
                save_output(log, src, dst, n)
            self.assertFalse(dst.exists())
        src.write_bytes(hdr + payload)
        save_output(log, src, dst, n)
        self.assertEqual(dst.read_bytes(), data)
        wait_for(log, 0)

    def test_incomplete_run(self):
        path = self.d / "partial.log"
        with self.assertRaises(RuntimeError):
            wait_for(path, 0)
        path.write_text("START\n")
        with self.assertRaises(RuntimeError):
            wait_for(path, 0)

    def test_temperature(self):
        def sensor(name, value):
            hw = self.d / name
            hw.mkdir()
            (hw / "name").write_text("blackhole\n")
            (hw / "temp1_input").write_text(str(value))
            return hw

        with self.assertRaises(RuntimeError):
            temperature(hwmon=self.d)
        hw = sensor("hwmon9", 60001)
        with self.assertRaises(TimeoutError):
            temperature(timeout=0, hwmon=self.d)
        (hw / "temp1_input").write_text("60000")
        self.assertEqual(temperature(hwmon=self.d), (hw, 60000))
        sensor("hwmon2", 44000)
        with self.assertRaises(RuntimeError):
            temperature(hwmon=self.d)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for resuming and collecting a uniform timing sweep."""

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from check import FORMATS, SIZES
from collect import uniform_logs


class Measurements(unittest.TestCase):
    def test_bad_marker_stops_the_entire_sweep(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            scripts = snapshot / "run/scripts"
            scripts.mkdir(parents=True)
            # Use the actual route iterator without installing a device launcher.
            for name in ("device_lock.sh", "routes.sh", "routes.tsv", "lib"):
                (scripts / name).symlink_to(here.parent / "scripts" / name)
            digest = hashlib.sha256((scripts / "routes.tsv").read_bytes()).hexdigest()
            for manifest in ("src.sha256", "binaries.sha256"):
                (snapshot / manifest).write_text(f"{digest}  scripts/routes.tsv\n")
            folder = snapshot / "log"
            folder.mkdir()
            for scheme in ("I", "II"):
                for fmt in FORMATS:
                    for n in SIZES:
                        (folder / f"{scheme}-{fmt}-{n}.ok").write_text("wrong.log\n")
            result = subprocess.run(
                ["bash", here / "measure.sh", snapshot],
                env=dict(os.environ, TT_DEVICE_LOCK=str(snapshot / "device.lock"), TT_DEVICE_LOCK_HELD="0"),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stderr.count("Invalid or stale measurement marker"), 1)
            self.assertNotIn("DONE", result.stdout)

    def test_complete_matrix_and_attempt_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for scheme in ("I", "II"):
                for fmt in FORMATS:
                    for n in SIZES:
                        stem = f"{scheme}-{fmt}-{n}"
                        (folder / (stem + ".ok")).write_text(stem + "-2.log\n")
            (folder / "auto-3520-II-1.ok").write_text("unrelated.log\n")
            self.assertEqual(len(list(uniform_logs(folder))), 48)
            marker = folder / "II-bfp8-3520.ok"
            for bad in ("../II-bfp8-3520-2.log", "II-bfp8-3520-4.log", "I-bfp8-3520-2.log", ""):
                marker.write_text(bad)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    list(uniform_logs(folder))
            marker.rename(folder / "missing")
            with self.assertRaises(FileNotFoundError):
                list(uniform_logs(folder))


if __name__ == "__main__":
    unittest.main()

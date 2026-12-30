"""Parser tests only. Synthetic log strings stay in memory, never in the dataset."""

import csv
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import results as study


class GpuReportTest(unittest.TestCase):
    def setUp(self):
        self.base = study.validate(study.read(study.CSV))
        self.native, self.adp = Path("native"), Path("adp")
        self.cases = {}
        for n, case in study.GPU_CASES:
            ref = self.base[n, case, "OpenBLAS"]
            name = case if case in ("bike", "cancel") else "random"
            for folder in (self.native, self.adp):
                mode = "native" if folder == self.native else "adp-requested"
                lines = [
                    f"env OZ_PHI={case} ./gpu {n}",
                    f"DEVICE,name=fixture,cc=0.0,driver=0,runtime=0,cublas=0,policy={mode},uuid={'a'*32}",
                    f"OPERANDS,case={name},n={n},ahash={ref['ahash']},bhash={ref['bhash']}",
                    "Reference: Dot2",
                    f"BASELINE,backend=cuBLAS,n={n},warm_s=10,iters=3,ms=1,"
                    f"chash=0123456789abcdef,rel_fro={2**-52},bits=52.00",
                ]
                if folder == self.adp:
                    lines.append("EMULATION,strategy=eager,control=dynamic,offset=0,maxbits=64")
                self.cases[folder, f"gpu-{n}-{case}"] = "\n".join(lines)

    def run_comparison(self):
        def record(folder, tag):
            return self.cases[folder, tag], "test-only"

        with patch.object(study, "record", record), patch.object(Path, "write_text") as write, patch(
            "builtins.print"
        ):
            study.gpu_report(self.base, self.native, self.adp)
            return list(csv.DictReader(io.StringIO(write.call_args.args[0])))

    def test_matched(self):
        rows = self.run_comparison()
        self.assertEqual(len(rows), 50)
        gpu = [r for r in rows if r["method"].startswith("cuBLAS")]
        self.assertEqual(len(gpu), 20)
        self.assertTrue(all(r["reached53"] == "0" for r in gpu))
        self.assertEqual(sum(bool(r["host_selection_ms"]) for r in rows), 14)

    def test_invalid(self):
        key = self.adp, "gpu-3520-bike"
        original = self.cases[key]
        for old, new in (
            ("adp-requested", "native"),
            ("dynamic", "fixed"),
            ("uuid=a", "uuid=b"),
            ("ahash=", "ahash=0"),
            ("bits=52.00", "bits=53.00"),
            ("warm_s=10", "warm_s=9"),
        ):
            with self.subTest(old=old):
                self.cases[key] = original.replace(old, new)
                with self.assertRaises((AssertionError, ValueError)):
                    self.run_comparison()


if __name__ == "__main__":
    unittest.main()

"""Synthetic protocol tests. No GPU, timing data or files required."""

import unittest

from rtx import CASES, GPU, parse


class Grid(unittest.TestCase):
    def setUp(self):
        self.case = CASES[0]
        n = int(self.case["n"])
        self.raw = (
            "OPERANDS,case=random,n={n},ahash={ahash},bhash={bhash}\n".format(**self.case)
            + f"DEVICE,name={GPU},cc=12.0,policy=gemmul8,gpu_digest={'0' * 64}\n"
        )
        for fast in [0, 1]:
            for method, start in [("INT8", 14), ("FP8", 10)]:
                for s in range(start, start + 3):
                    ch = f"{s + fast * 100:016x}"
                    self.raw += (
                        f"BASELINE,backend={method},moduli={s},fastmode={fast},reuse=0,workspace=1,"
                        f"n={n},warm_s=10,iters=3,ms=1,chash={ch},rel_fro={2**-52},bits=52.00\n"
                        f"ERR,device={method},chash={ch},fro={2**-52},bits=52,gamma={n / (2**53 - n)},"
                        f"worst=1.5,count=2,total={n * n},zeros=0,i=0,j=1,quad=1.5\n"
                    )

    def test_keep_violations(self):
        _, rows = parse(self.raw, self.case, "gemmul8")
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["violations"] == "2" and r["bits"] == 52 for r in rows))

    def test_reject_bad_output(self):
        for key in [
            "count=2",
            "reuse=0",
            "iters=3",
            "fastmode=1",
            "warm_s=10",
            "quad=1.5",
            "total=198246400",
            self.case["ahash"],
            "ERR,device",
            "moduli=16",
        ]:
            with self.subTest(key=key), self.assertRaises((KeyError, ValueError)):
                parse(
                    self.raw.replace(
                        key, key.split("=")[0] + "=0" if key != "reuse=0" else "reuse=1", 1
                    ),
                    self.case,
                    "gemmul8",
                )


if __name__ == "__main__":
    unittest.main()

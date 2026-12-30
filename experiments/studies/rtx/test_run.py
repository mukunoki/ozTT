"""In-memory parser tests. These are not measurements."""
import unittest
import run


def fixture(mode):
    policy = "adp-requested" if mode == "adp" else mode
    raw = (f"DEVICE,name=test,cc=0.0,driver=1,runtime=1,cublas=1,policy={policy},gpu_digest={'a'*64}\n"
           "OPERANDS,case=random,n=3520,ahash=2c400919fffe3324,bhash=959e8386a35de40e\n"
           "Reference: Dot2\n")
    if mode == "adp":
        raw += "EMULATION,strategy=eager,control=dynamic,offset=0,maxbits=64\n"
    for name, count in run.EXPECTED[mode]:
        extra = f"moduli={count},fastmode=0,reuse=0,workspace=10," if count else ""
        raw += (f"BASELINE,backend={name},{extra}n=3520,warm_s=10,iters=3,ms=2,"
                f"chash=1234567890abcdef,rel_fro={2**-53},bits=53.00\n")
    return raw


class RecordTest(unittest.TestCase):
    def test_threshold(self):
        for mode in run.EXPECTED:
            raw = fixture(mode)
            _, data = run.parse(raw, 3520, mode)
            self.assertTrue(all(row["reached53"] == 1 for row in data))
            # A displayed 53.00 alone does not establish a pass.
            _, data = run.parse(raw.replace(str(2**-53), str(1.0001*2**-53)), 3520, mode)
            self.assertTrue(all(row["reached53"] == 0 for row in data))

    def test_reject(self):
        for old, new in (("ahash=2", "ahash=3"), ("moduli=14", "moduli=13"), ("fastmode=0", "fastmode=1"),
                         ("warm_s=10", "warm_s=9"), ("ms=2", "ms=nan"), ("Dot2", "other"),
                         ("bits=53", "bits=54"), ("reuse=0", "reuse=1"), ("iters=3", "iters=1")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                run.parse(fixture("gemmul8").replace(old, new, 1), 3520, "gemmul8")


if __name__ == "__main__":
    unittest.main()

"""Separate optional Oz-FP4 results. Do not change the native/GEMMul8 protocol."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from run import SIZES, operands, require

REV = "dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f"


def dimension(n, scheme):
    # The inner loads and the final stores in these two kernels are unmasked.
    block = {"I": 256, "II": 128}[scheme]
    return ((n + block - 1) // block) * block


def prepare(path, n, hashes=None):
    for k in list(os.environ):
        if k.startswith(("OZ_", "OZ2_", "PAPER_")):
            del os.environ[k]
    lib = ct.CDLL(str(path.resolve()))
    pointer = ct.c_void_p
    u64 = ct.c_uint64
    lib.prepare.argtypes = [ct.c_uint32, ct.POINTER(pointer), ct.POINTER(pointer),
                            ct.POINTER(u64), ct.POINTER(u64)]
    lib.compare_result.argtypes = [pointer, ct.c_size_t, ct.POINTER(ct.c_double), ct.POINTER(u64)]
    a, b, ah, bh = pointer(), pointer(), u64(), u64()
    require(lib.prepare(n, a, b, ah, bh) == 0, "operand generation")
    if hashes is None:
        op = operands(f"OPERANDS,case=random,n={n},ahash={ah.value:016x},bhash={bh.value:016x}", n)
    else:
        op = dict(case="random", n=str(n), ahash=f"{ah.value:016x}", bhash=f"{bh.value:016x}")
        require(hashes == [op["ahash"], op["bhash"]], "practical input hashes")
    print("input OK", op, flush=True)
    return lib, a.value, b.value, op


def measure(torch, scheme, fn, a, b):
    n = a.shape[0]
    m = dimension(n, scheme)

    def call():
        if m == n:
            return fn(a, b)
        # Charge both device-side padding and materialization of the n x n output.
        pad = (0, m-n, 0, m-n)
        result = fn(torch.nn.functional.pad(a, pad), torch.nn.functional.pad(b, pad))
        return result[:n, :n].contiguous()

    call()  # Compile Triton before warm-up.
    torch.cuda.synchronize()
    start = perf_counter()
    while True:
        call()
        torch.cuda.synchronize()
        warm = perf_counter() - start
        if warm >= 10:
            break
    start = perf_counter()
    for _ in range(2):
        call()
    out = call()
    torch.cuda.synchronize()
    ms = (perf_counter() - start) * 1000 / 3
    require(out.is_cuda and out.dtype == torch.float64 and out.shape == (n, n), "FP64 output")
    return out.contiguous().cpu(), dict(scheme=scheme, physical_n=m, iters=3, warm_s=warm,
                                        ms=ms, TFLOPS=2*n**3/(ms*1e9))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("n", type=int, choices=SIZES)
    cli.add_argument("--repo", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--scheme", choices=("I", "II", "both"), default="both")
    cli.add_argument("--check-only", action="store_true")
    cli.add_argument("--input-hashes", nargs=2)
    args = cli.parse_args()
    n = args.n
    lib, ap, bp, op = prepare(args.reference, n, args.input_hashes)
    if args.check_only:
        return
    require(args.repo and args.output and not args.output.exists(), "need --repo and a fresh --output")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip()
    require(commit == REV, "Oz-FP4 revision")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=args.repo, check=True)
    import torch
    import triton
    require(torch.cuda.get_device_capability(0) == (12, 0), "Oz-FP4 requires sm_120")
    root = args.repo.resolve() / "kernel"
    sys.path[:0] = [str(root / p) for p in ("g37_i_fastest", "g17_fp4mod2_dgemm")]
    from bench_g37 import dgemm_i_g37
    from dgemm_ii import dgemm_ii_fused_tn

    def upload(p):
        buf = (ct.c_double * (n*n)).from_address(p)
        return torch.frombuffer(buf, dtype=torch.float64).reshape(n, n).cuda()

    a, b = upload(ap), upload(bp)
    results = []
    methods = [("I", dgemm_i_g37, {"p": 15}), ("II", dgemm_ii_fused_tn, {"moduli": 19})]
    for name, fn, config in methods:
        if args.scheme not in (name, "both"):
            continue
        torch.cuda.empty_cache()
        out, row = measure(torch, name, fn, a, b)
        rel, ch = ct.c_double(), ct.c_uint64()
        require(lib.compare_result(out.data_ptr(), out.numel(), rel, ch) == 0 and rel.value > 0, "Dot2")
        row.update(config, rel_fro=rel.value, bits=-math.log2(rel.value),
                   reached53=rel.value <= 2**-53, chash=f"{ch.value:016x}")
        results.append(row)
        print(row, flush=True)
        del out
    report = dict(**op, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                  cuda=torch.version.cuda, triton=triton.__version__, ozfp4=commit,
                  reference_sha256=sha256(args.reference.read_bytes()).hexdigest(), results=results)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

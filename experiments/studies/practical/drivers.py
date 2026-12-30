"""Build isolated drivers for held-out seeds, scaled Horner and six-digit BFP8_b CRT experiments."""

import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "src"
D = Path(sys.argv[1]).resolve()
if not D.is_relative_to(ROOT / "generated"):
    raise ValueError(D)
if sys.argv[3:] not in ([], ["--cached"], ["--headers-only"]):
    raise ValueError(f"unknown build option: {sys.argv[3:]}")

SEED = 'oz_env::u32("PRACTICAL_SEED", 7, 1, 1000000)'


def change(path, old, new, count=1):
    source = path.read_text()
    if source.count(old) != count:
        raise ValueError((path, old))
    path.write_text(source.replace(old, new))


def seed_header(root):
    # Use the same value for the generator and CONFIG. The original drivers
    # have no seed option and use the default of 7 for both.
    path = root / "common/oz_driver.hpp"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC / "common/oz_driver.hpp", path)
    change(path, "oz_eval::input_desc()", f"oz_eval::input_desc({SEED})")


def seed(i, path):
    op = "op.A, op.Bm, c.M, c.K, c.N" if i == 1 else "A, B, r.M, r.K, r.N"
    change(
        path,
        "oz_eval::gen_operands(" + op + ");",
        f"oz_eval::gen_operands({op}, {SEED});",
    )


def private_driver(i, *, seeded=True):
    root = D / sys.argv[2]
    for part in ("common", f"ozaki{i}"):
        shutil.copytree(SRC / part, root / part, dirs_exist_ok=True)
    if seeded:
        seed_header(root)
        seed(i, root / f"ozaki{i}/ozaki{i}_main.cpp")
    return root


def build(pair):
    if sys.argv[3:] == ["--headers-only"]:
        # The host replay only needs the patched headers, not TT-Metalium.
        return
    i, fmt = pair
    name = f"ozaki{i}_{fmt}"
    main = f"ozaki{i}/ozaki{i}_main.cpp"
    cmd = shlex.split((SRC / f"build/{name}.cmd").read_text().splitlines()[1])
    root = SRC
    if len(sys.argv) > 2:
        root = D / sys.argv[2]
        name_out = sys.argv[2] + "_bfp8"
        idx = next(j for j, x in enumerate(cmd) if x.startswith("-DOZ_SRC_DIR="))
        cmd[idx] = f'-DOZ_SRC_DIR="{root}/"'
        if sys.argv[3:] == ["--cached"]:
            # Reuse exactly the same two Dot2 words across plans. This
            # affects only host verification, outside the timed regions.
            shutil.copyfile(Path(__file__).parent / "wide/retune/reference.hpp", root / "retune_ref.hpp")
            cmd += ["-include", "retune_ref.hpp"]
            change(root / main, "oz_eval::reference_gemm(",
                   'retune::load(std::getenv("RETUNE_REF"), ')
    else:
        name_out = name
        cmd[cmd.index(main)] = str(D / f"sample{i}.cpp")
    cmd = [x.replace("build/" + name, str(D / name_out)) for x in cmd]
    print("building", name_out, flush=True)
    subprocess.run(cmd, cwd=root, check=True)


if len(sys.argv) == 2:
    seed_header(D)
    for i in (1, 2):
        dest = D / f"sample{i}.cpp"
        shutil.copyfile(SRC / f"ozaki{i}/ozaki{i}_main.cpp", dest)
        seed(i, dest)
    jobs = [(i, f) for i in (1, 2) for f in ("bfp8", "bf16", "fp16", "fp32", "fp8", "int8", "bfp4", "bfp2")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(build, jobs))
elif sys.argv[2] in ("base1", "base2"):
    i = int(sys.argv[2][-1])
    private_driver(i)
    build((i, "bfp8"))
elif sys.argv[2] == "odd":
    # Change only the first inner dimension, before host references and device input splitting.
    root = private_driver(2, seeded=False)
    gen = "oz_eval::gen_operands(A, B, r.M, r.K, r.N);"
    change(root / "ozaki2/ozaki2_main.cpp", gen, gen + """
    if (A.front() != 0.7500000000001075 || B.front() != A.front()) return 2;
    for (uint32_t i = 0; i < r.M; ++i) A[size_t(i)*r.K] += 3720 * 0x1p-54;
    for (uint32_t j = 0; j < r.N; ++j) B[j] += 3660 * 0x1p-54;""")
    build((2, "bfp8"))
elif sys.argv[2] in ("six", "six5", "grid", "shift", "twosum", "fine", "norm", "raised", "zero"):
    # Private scheme II builds. Separate quantization width from the
    # number of reciprocal fragments in the second CRT pass.
    root = private_driver(2)
    oz = root / "ozaki2"
    kernels = oz / "kernels"
    change(root / "common/oz_knobs.hpp", "W_II, 1, 100, R_DIAG", "W_II, 1, 120, R_DIAG")
    change(kernels / "oz2_limits.h", "OZ2_MAXDIGIT = 5;", "OZ2_MAXDIGIT = 6;")
    change(
        oz / "ozaki2_plan.hpp",
        "r.ND = (b > 4 * OZ2_DIGIT_BITS)",
        "r.ND = (b > 5 * OZ2_DIGIT_BITS) ? 6u : (b > 4 * OZ2_DIGIT_BITS)",
    )
    mods = oz / "ozaki2_moduli.h"
    stages = oz / "ozaki2_stages.hpp"
    if sys.argv[2] in ("raised", "norm"):
        # A six-digit window can exhaust the banded search budget before
        # the first feasible set. Keep the same ordering and early exit.
        change(oz / "ozaki2_awe.h", "false, unused, OZ2_AWE_NEW_BUDGET);",
               "false, unused, 5 * OZ2_AWE_NEW_BUDGET);")
        # In these experiments an explicit width must be achieved even
        # when the table fallback produces a usable, narrower CRT window.
        change(oz / "ozaki2_plan.hpp", "    r.b = b;",
               """    if (b_env && b != *k.b) {
        std::fprintf(stderr, "OZ2_B=%u, selected b=%u\\n", (unsigned)*k.b, b);
        return false;
    }
    r.b = b;""")
    for path in (mods, stages):
        change(path, "c0, c1, c2, c3;", "c0, c1, c2, c3, c4;")
    change(
        mods,
        "o.c3.push_back(",
        "o.c4.push_back(pow2mod(5 * OZ2_DIGIT_BITS, mm));\n        o.c3.push_back(",
    )
    change(stages, "g.c3 = cut(mo.c3);", "g.c3 = cut(mo.c3); g.c4 = cut(mo.c4);")
    change(stages, "mo.c2[i], mo.c3[i]};", "mo.c2[i], mo.c3[i], mo.c4[i]};")
    change(
        kernels / "oz2_digits.h",
        "if constexpr (OZ2_NDIGIT >= 5) copy_tile(",
        "if constexpr (OZ2_NDIGIT >= 6) copy_tile(cb_dhi, OZ2_NDIGIT - 6, 5);\n    if constexpr (OZ2_NDIGIT >= 5) copy_tile(",
    )
    # Keep the same base and reduce each weighted digit before adding
    # the next one. Register 5 is free until the residue is split.
    change(
        kernels / "oz2_digit_proc.h",
        "        if constexpr (ND >= 5) {",
        """        if constexpr (ND >= 6) {
            ld(5, 5); ModRound(w, 5, 5, 4, m, rinv); AddMul(w, 2, 5, c[4], 2);
            ModRound(w, 2, 2, 4, m, rinv);
        }
        if constexpr (ND >= 5) {""",
    )
    if sys.argv[2] != "six":
        change(mods, "#define OZ2_NRP2 3", "#define OZ2_NRP2 5")
        # 1 - m*sum1 is an exact dyadic in binary128. Divide only after
        # subtraction to preserve the low bits of the residual.
        change(mods, "v = r - sum1;", "v = (1 - (__float128)mm * sum1) / (__float128)mm;")
    if sys.argv[2] in ("grid", "shift", "fine", "norm"):
        # Carry four extra bits on the dyadic grid.
        change(mods, "#define OZ2_RGRAN 64", "#define OZ2_RGRAN 68")
    if sys.argv[2] == "zero":
        # Negative control: remove only subnormal coefficients on the host.
        change(mods, "o.rp2.push_back(p2);",
               "for (float& f : p2) if (std::abs(f) < 0x1p-126f) f = 0.0f; o.rp2.push_back(p2);")
    if sys.argv[2] in ("shift", "norm", "raised"):
        # Move the residual away from FP32 subnormals until fixed-point assembly.
        change(mods, "v = (1 - (__float128)mm", "v = 0x1p32Q * (1 - (__float128)mm")
        asm = root / "common/kernels/f64_tf.h"
        change(
            asm,
            "const uint32_t* limb, uint32_t nl) {",
            "const uint32_t* limb, uint32_t nl, int32_t shift = 0) {",
        )
        change(asm, "a128_term(a, sig, e - 26);", "a128_term(a, sig, e - 26 - shift);")
        change(
            kernels / "recon_elem.h",
            "            a128_add_limbs(a, lb, 3u);",
            "            a128_add_limbs(a, lb, 3u, 32);",
        )
    if sys.argv[2] in ("twosum", "fine", "norm"):
        # Renormalize the three words after each modulus. Use full TwoSum
        # since cancellation makes their relative magnitudes unpredictable.
        fold = "w.Cpy(acc_hi, term); w.Rnd(term); w.Sub(acc_hi, term, acc_hi);"
        calls = [fold]
        for a, b in [("acc_mid", "acc_lo"), ("acc_hi", "acc_mid"), ("acc_mid", "acc_lo")]:
            calls += [
                f"sfpu_proc::TwoSum(w, {a}, {b}, tmp0, tmp1, tmp2, term);",
                f"w.Cpy(tmp0, {a}); w.Cpy(tmp1, {b});",
            ]
        change(kernels / "recon_crt_proc.h", fold, "\n    ".join(calls))
    build((2, "bfp8"))
elif sys.argv[2] in ("extended", "boost", "wide1"):
    # Private BFP8_b build. All four loads, including the high/low halves of
    # an INT32 group, use the same scale. Undo it once in the output exponent.
    root = private_driver(1)
    plan = root / "ozaki1/ozaki1_plan.hpp"
    change(
        plan,
        "if (!oz_horner_fits((uint32_t)c.radix, c.K, c.L)) {",
        """if (c.radix != 64 || c.L > 20 ||
               std::log2(double(c.K)) + 6.0*(c.L+2) + 12.0 - 32.0 >= 128.0) {""",
    )
    adaptive = sys.argv[2] == "wide1"
    # A coefficient can vanish for |x| < 2^-81. With 13 radix-64
    # digits even the last digit rounds such inputs to zero (6*13=78).
    # Leave the ordinary path unchanged and specialize longer plans.
    scale = "L + 1 >= 14 ? 0x1p32L : 1.0L" if adaptive else "0x1p32L"
    change(plan, "long double w = 1.0L;", f"long double w = {scale};")
    change(
        plan,
        "rs.lreg = kn.lreg;",
        """if (!kn.lreg || dg.softfloat || dg.recon_probe) return std::nullopt;
    rs.lreg = true;""",
    )
    kernel = root / "ozaki1/kernels/recon_horner_lreg.h"
    for name, num in [("value", 2), ("hi", 1), ("lo", 1)]:
        value = f"In::{name}(t).get()"
        scaled = f"LregDev::mul({value}, LregDev::con(0x1p-32f))"
        if adaptive:
            scaled = f"(get_compile_time_arg_val(oz1_args::RC_NDIAG) >= 14 ? {scaled} : {value})"
        change(kernel, value, scaled, num)
    if adaptive:
        asm = root / "common/kernels/slice_lreg.h"
        change(asm, "ALWI void lreg_split_f64(", "template<bool Wide> ALWI void lreg_split_f64(")
        change(asm, "ex += -45;", "ex += (Wide ? -23 : -45);")
        change(asm, "w.r[dst::acc_mid] = (fb * s).get();", """if constexpr (Wide) {
        w.r[dst::acc_mid] = (fb * s * 0x1p-22f).get();
        w.r[dst::acc_lo] = (c * s * 0x1p-29f).get();
        return;
    }
    w.r[dst::acc_mid] = (fb * s).get();""")
        change(root / "ozaki1/kernels/slice_tf_body.h",
               "lreg_split_f64(w);", "lreg_split_f64<(NSLICE >= 14)>(w);")
    if sys.argv[2] == "boost":
        # Raise the auxiliary power of two by 22 bits, then undo it after
        # multiplication by the signed 23-bit field and the low 7 bits.
        asm = root / "common/kernels/slice_lreg.h"
        change(asm, "ex += -45;", "ex += -23;")
        change(asm, "(fb * s).get()", "(fb * s * 0x1p-22f).get()")
        change(asm, "(c * s * OZ_TF_LO_SCALE).get()", "(c * s * 0x1p-29f).get()")
    build((1, "bfp8"))
else:
    raise ValueError(sys.argv[2])

// SPDX-License-Identifier: Apache-2.0
#pragma once
// State shared by the selection, accumulation and reconstruction steps.
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "ozaki2/format.hpp"
#include "ozaki2/products.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// Decomposition of the reciprocals 1/m_i used by the reconstruction (see oz2_crt_constants).
//   OZ2_RGRAN     common granularity 2^-OZ2_RGRAN of the first pass of the two-pass
//                 reconstruction. The integer part is folded per modulus, so the
//                 accumulation needs a little more than 1+RGRAN bits and fits the
//                 triple-float.
//   OZ2_NRP1/2    number of 12-bit fragments of the first / second pass.
//   OZ2_NRP0      number of fragments of the plain decomposition of the one-pass reconstruction.
// Every count is at most OZ2_MAXRP, the length of the fixed arrays in recon_crt.cpp.
#define OZ2_RGRAN 64
#define OZ2_NRP1 5
#define OZ2_NRP2 3

#define OZ2_NRP0 5
static_assert(OZ2_NRP0 <= OZ2_MAXRP && OZ2_NRP1 <= OZ2_MAXRP && OZ2_NRP2 <= OZ2_MAXRP,
              "the number of reciprocal fragments exceeds OZ2_MAXRP, the fixed array length in recon_crt.cpp");

// The window condition |C'| < M/2 is strict: with |C'| = M/2 exactly, +M/2 and -M/2 have
// the same residues for every modulus and the CRT cannot tell them apart. The comparison
// in log2 therefore carries this width. It is far larger than the rounding of the log2
// sums (about 1e-13) and far smaller than the step between usable products of moduli, so
// only the case of exact equality falls inside it.
#define OZ2_WIN_EPS 1e-9

// Largest excess over the window [bits] up to which the reselection of the last two moduli
// compares candidates with equal product counts by "fewer outputs and digit planes"
// instead of by excess (oz2_reselect_tail). One bit of excess costs about one bit of the
// maximum element-wise relative error.
#define OZ2_TAIL_EXCESS_TOL 0.25

// acc_bits of the moduli selection: the width within which the reconstruction reads the
// INT8 GEMM output C_i exactly. C_i is a sign-magnitude int32 decoded as two planes (upper
// 15 and lower 16 bits), so 31 bits. The digit formats check K*d^2 <= 2^24 instead.
#define OZ2_ACC_BITS 31

// Accuracy target [bits]: the significand width of FP64.
inline constexpr int OZ2_TARGET_BITS = 53;

// Default cap on the width b: the target plus one bit, because the scaled row/column
// maximum lies in (0.5, 1].
inline constexpr int OZ2_B_DEFAULT = 54;
static_assert(OZ2_B_DEFAULT == OZ2_TARGET_BITS + 1,
              "OZ2_B_DEFAULT is the accuracy target plus the one bit of the normalization");

// Result of the moduli selection: the set, the width, the layout of the digit planes and
// the per-modulus constants for the kernels.
struct Ozaki2Moduli {
    bool ok = false;  // a usable set was found
    int s = 0;        // number of moduli
    int nprod = 0;    // matrix products (digit products) in total: per modulus 3 for two
                      // digits (4 for WIDE), 1 for one digit, n^2 for balanced n digits
                      // (n(n+1)/2 if m divides q^n), 1 for INT8

    int nplane = 0;  // digit planes in total (per modulus: Karatsuba 3, balanced n digits
                     // n, one digit 1, otherwise 2; INT8: 1 residue plane)

    int maxg = 1;  // largest number of digit products concatenated along K into one GEMM
                   // (maximum of maxg_m); decides the layout of the slice planes

    std::vector<int> maxg_m;  // concatenation bound per modulus (1 for one-digit moduli)

    uint32_t horner_mask = 0;       // one GEMM launch for all digit groups of a selected modulus
    std::vector<uint8_t> mid_fold;  // reduce between the two cross products
    int nout = 0;                   // GEMMs after concatenation (nprod products merged into nout outputs)
    bool fold_first = false;        // the composition reduces the digit products modulo m first

    bool acc_ok = true;  // the accumulation conditions hold; if not, ok is false as well and
                         // the cause is K, not the number of moduli

    // Every accumulation condition that failed, in the order of the checks (empty when all
    // hold). why is
    //   "int8"     INT8: the GEMM output bound K*floor(m/2)^2 (val) of modulus m exceeds 2^31-1
    //   "digit"    the digit-product bound K*d^2 (val) exceeds the exact FP32 integers, 2^24
    //   "one"      the GEMM output bound K*R^2 plus the modulus (val; R is d) of the one-digit
    //              modulus m exceeds 2^24
    //   "compose"  some modulus cannot be reduced first, and the sum of the 2^12-split
    //              composition (val) of modulus m reaches 2^22
    struct AccFail {
        std::string why;
        int m = 0, d = 0;
        double val = 0.0;
    };
    std::vector<AccFail> acc_fails;

    // Cap on the candidate moduli (INT8: the smaller of the path cap and the largest m with
    // K*floor(m/2)^2 <= 2^acc_bits - 1; other paths: the path cap), and the number of
    // candidates obtained before surplus moduli were dropped. The error messages use them
    // to tell "all candidates are in use" from "the limit on the number of moduli is too
    // small". For a set chosen by the stage-time model (model_set) ncand is the size of
    // that set, not a count of candidates.
    int m_cap = 0, ncand = 0;
    bool model_set = false;
    int b = 23;          // integer width: bits kept of each scaled operand
    std::vector<int> m;  // the moduli (pairwise coprime)

    std::vector<int> q;  // radix of the digits (sqrt(m) for squares, 16 or 8 for Karatsuba,
                         // near sqrt(m) for WIDE, 2d+1 for balanced digits, 1 for one digit,
                         // 0 for INT8)

    std::vector<int> mode;    // splitting method (OZ2_SPLIT_*)
    std::vector<int> poff;    // first digit plane of modulus i (running total)
    std::vector<float> rinv;  // f32(1/m_i)
    std::vector<int> yi;      // (M/m_i)^{-1} mod m_i, the CRT coefficient

    // 1/m_i split into 12-bit fragments that stay exact when multiplied by k_i (construction
    // and reasons in oz2_crt_constants). rp1 and rp2 belong to the first and second pass
    // of the two-pass reconstruction, rp0 to the one-pass reconstruction.
    //   rp1  fragments of R_i, 1/m_i rounded to the common granularity 2^-OZ2_RGRAN (the
    //        accumulation is exact)
    //   rp2  fragments of the remainder 1/m_i - R_i (either sign)
    //   rp0  plain decomposition without a common granularity; the absolute accuracy of
    //        the fraction saturates near 2^-67
    std::vector<std::array<float, OZ2_NRP1>> rp1;
    std::vector<std::array<float, OZ2_NRP2>> rp2;
    std::vector<std::array<float, OZ2_NRP0>> rp0;
    std::vector<float> c0, c1, c2, c3;  // 2^20, 2^40, 2^60, 2^80 mod m_i: weights of the digits of A' (c2 with
                                        // 4 or more digits, c3 with 5)
    std::vector<float> m16;             // 2^16 mod m_i, for decoding the int32 C_i as two planes (INT8)
    long double KMl = 0.0L;             // M * 2^-2b, the final scale (64-bit significand). The device splits
                                        // it into a 64-bit significand and an exponent and multiplies in
                                        // integers; a double constant would add a relative 2^-53 everywhere.
};

// Conditions of the path, fixed during the selection (smax and mod_cap after the fallback
// of FP8 to dense digits for large K).
struct Oz2SelRoute {
    uint32_t K;
    int mod_cap, acc_bits, digit_max, smax;
    Oz2Ndig ndig;

    // With digit splitting only moduli whose digits fit digit_max are usable.
    bool usable(int mm) const { return oz2_usable(mm, digit_max, ndig, smax); }
    // Matrix products of one modulus.
    int nprod(int mm) const { return digit_max ? oz2_digit_prods(mm, digit_max, ndig) : 1; }
};

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

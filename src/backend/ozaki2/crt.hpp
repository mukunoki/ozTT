// SPDX-License-Identifier: Apache-2.0
#pragma once
// CRT coefficients, reciprocal fragments and reconstruction parameters.
#include <algorithm>
#include <array>
#include <cmath>
#include <quadmath.h>
#include "ozaki2/moduli_types.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

static inline float o2_f32(double x) { return (float)x; }

// Inverse of a modulo mod (a > 0, gcd(a, mod) = 1; extended Euclid).
static inline long o2_inv(long a, long mod) {
    long t = 0, nt = 1, r = mod, nr = a % mod;
    while (nr != 0) {
        const long q = r / nr;
        long tmp = t - q * nt;
        t = nt;
        nt = tmp;
        tmp = r - q * nr;
        r = nr;
        nr = tmp;
    }
    if (t < 0) t += mod;
    return t;
}

// Per-modulus constants for the CRT and for the slicing and reconstruction kernels, at
// width o.b.
static inline void oz2_crt_constants(Ozaki2Moduli& o) {
    const int b = o.b;
    // CRT coefficient y_i = (prod_{j != i} m_j)^{-1} mod m_i. The product is reduced
    // modulo m_i at every step, so no multi-precision integer is needed.
    for (int i = 0; i < o.s; ++i) {
        long P = 1, mi = o.m[i];
        for (int j = 0; j < o.s; ++j)
            if (j != i) P = (P * (o.m[j] % mi)) % mi;
        o.yi.push_back((int)o2_inv(P, mi));
    }
    // KM = M * 2^-2b in long double: with b = 54 the product M is about 2^125 and, with the
    // excess, overflows even a signed __int128.
    long double Mld = 1.0L;
    for (int mm : o.m) Mld *= (long double)mm;
    o.KMl = Mld * std::pow(2.0L, -2.0 * b);

    // Split 1/m_i into 12-bit fragments that stay exact when multiplied by k_i.
    // |k_i| <= oz2_crt_k_bound(m_i) = floor(m_i/2) + 1 and the largest modulus cap is 4096,
    // so |k_i| <= 2049 (12 bits); with 12-bit fragments the product has 24 bits, exactly the
    // significand of FP32. There is no margin: a modulus cap above 4096 or wider fragments
    // break this.
    // Two decompositions exist (the two passes of recon_crt.cpp):
    //   rp1  fragments of R_i, 1/m_i rounded to the common absolute granularity 2^-OZ2_RGRAN.
    //        R_i is a multiple of the granularity and k_i is an integer, so k_i*R_i and
    //        the sum are multiples as well, and the accumulation is exact as long as the
    //        sum fits the 72 bits of the triple-float.
    //   rp2  fragments of the remainder 1/m_i - R_i (R_i is rounded to nearest, so either
    //        sign; magnitude at most 2^-RGRAN). The values are small, so accumulating
    //        them in the same triple-float has a negligible absolute error.
    // The remainders are kept in __float128: with long double (64-bit significand) the
    // remainder is known to 2^-64 only when the third fragment is made.
    const float SPL = 4097.0f;
    auto top12 = [&](__float128 v) {  // the top 12 bits of v, as FP32
        const float p = (float)(double)v;
        if (p == 0.0f) return 0.0f;
        const float c = o2_f32((double)SPL * (double)p);
        return o2_f32((double)c - (double)o2_f32((double)c - (double)p));
    };
    for (int mm : o.m) {
        const __float128 r = (__float128)1 / (__float128)mm;
        const __float128 gran = powq((__float128)2, -(__float128)OZ2_RGRAN);
        const __float128 Rg = roundq(r / gran) * gran;  // R_i
        std::array<float, OZ2_NRP1> p1{};
        std::array<float, OZ2_NRP2> p2{};
        // Every fragment of rp1 has 12 bits: k_i times a fragment must be exact, or the first
        // pass loses the "multiple of the common granularity" property.
        __float128 v = Rg;
        for (int t = 0; t < OZ2_NRP1; ++t) {
            p1[t] = top12(v);
            v -= (__float128)p1[t];
        }
        const __float128 sum1 = Rg - v;  // what the fragments actually carry
        // rp2 is built from r - sum(rp1), not from r - R: if the fragments of rp1 did not
        // exhaust R, the rest moves to the second pass and the two passes still add up to
        // r. sum(rp1) is R without its low part, hence still a multiple of the granularity.
        // The last fragment of rp2 and of rp0 is a full FP32 value (24 bits) to gain width;
        // multiplying it by k rounds, but at that position the loss is negligible.
        v = r - sum1;
        for (int t = 0; t < OZ2_NRP2; ++t) {
            p2[t] = (t + 1 < OZ2_NRP2) ? top12(v) : (float)(double)v;
            v -= (__float128)p2[t];
        }
        std::array<float, OZ2_NRP0> p0{};  // plain decomposition
        v = r;
        for (int t = 0; t < OZ2_NRP0; ++t) {
            p0[t] = (t + 1 < OZ2_NRP0) ? top12(v) : (float)(double)v;
            v -= (__float128)p0[t];
        }
        o.rp1.push_back(p1);
        o.rp2.push_back(p2);
        o.rp0.push_back(p0);
        o.rinv.push_back((float)(double)r);  // approximation of 1/m for the residue computation
    }
    // Constants of the slicer: A' is made on the device as 3 to 5 radix-2^20 digits
    // (kernels/digits.h), which needs 2^20 mod m and 2^40 mod m (and 2^60, 2^80 mod m with
    // 4 or 5 digits). The weights are kept in [0, m).
    auto pow2mod = [](int e, long mod) {  // 2^e mod mod (e >= 0)
        long r = 1 % mod, base = 2 % mod;
        for (int i = 0; i < e; ++i) r = (r * base) % mod;
        return (float)r;
    };
    for (int mm : o.m) {
        o.c0.push_back(pow2mod(OZ2_DIGIT_BITS, mm));
        o.c1.push_back(pow2mod(2 * OZ2_DIGIT_BITS, mm));
        o.c2.push_back(pow2mod(3 * OZ2_DIGIT_BITS, mm));
        o.c3.push_back(pow2mod(4 * OZ2_DIGIT_BITS, mm));
        o.m16.push_back(pow2mod(16, mm));
    }
}

// Number of limbs of the reconstruction: 3 (triple-float, FP64-equivalent) or 2. One pass
// uses 3 when b >= 24. With two passes the writer of the first pass always reads 3 limbs
// to add them to the 128-bit fixed point, so both passes use 3 regardless of b.
static inline bool oz2_recon_limb3(const Ozaki2Moduli& mo, bool two_pass) { return two_pass || mo.b >= 24; }

// Compile-time argument RAWMASK of recon_crt.cpp (C_RAWMASK in recon_args.h): bit i is set
// for a one-digit modulus, whose residue plane holds the unreduced GEMM output; the kernel
// reduces those planes modulo m first.
static inline uint32_t oz2_recon_rawmask(const Ozaki2Moduli& mo) {
    uint32_t raw = 0;
    for (int i = 0; i < mo.s; i++)
        if (mo.mode[i] == OZ2_SPLIT_ONE) raw |= 1u << i;
    return raw;
}

// Bound floor(m/2) + 1 on |k_i| = |ModRound(r_i*y_i)| in recon_crt.cpp. r_i is a composed
// residue (|r_i| <= m/2) or a one-digit residue reduced by the reconstruction
// (|r_i| <= floor(m/2)+2, m <= 65), and 0 <= y_i < m, so |r_i*y_i| < 2^23 for m <= 4096.
// That can exceed 2^22, the range in which ModRound guarantees the symmetric residue; the
// overshoot is below 1, i.e. k_i exceeds floor(m/2) by 1 for some odd moduli.
static inline long oz2_crt_k_bound(int m) { return m / 2 + 1; }

// --- Number of reciprocal fragments added with tfAddSmall -------------------------------------
// The accumulation in recon_crt.cpp adds the last NSMALL_FRAG fragments with tfAddSmall,
// which skips the first TwoSum of the full triple-float addition. Its error bound assumes
// |v| <= eps for the added value; this function chooses eps and returns the count.
// eps is relative to the accumulator of the pass: the largest term
// vmax = max_{t,i} |k_i * RP[t][i]|, capped at 1 because the accumulator holds a fraction
// (|a0| <= 1). An absolute threshold would fail in the second pass of the two-pass
// reconstruction, whose fragments are what the first pass left (about 2^-60): every fragment
// would count as small and the top limb would never be used. With 7 bits of margin over
// ulp = 2^-23, eps = vmax * 2^-30.
// rp holds the fragments as [i*nrp + t] (modulus i, fragment t); m are the moduli.
static inline uint32_t oz2_choose_small_tail(const float* rp, uint32_t nrp, const int* m, uint32_t s) {
    if (nrp > 8) return 0;  // unexpected; 0 fragments is the safe side
    float worst[8] = {0};   // largest term per fragment
    float vmax = 0.f;       // largest term of the pass
    for (uint32_t t = 0; t < nrp; t++) {
        for (uint32_t i = 0; i < s; i++) {
            // term bound: |RP[t][i]| * max |k_i|
            const float v = std::fabs(rp[(size_t)i * nrp + t]) * (float)oz2_crt_k_bound(m[i]);
            if (v > worst[t]) worst[t] = v;
        }
        if (worst[t] > vmax) vmax = worst[t];
    }
    const float scale = vmax < 1.f ? vmax : 1.f;
    const float eps = (float)std::ldexp((double)scale, -30);
    uint32_t n = 0;  // trailing fragments added with tfAddSmall
    for (uint32_t t = nrp; t-- > 0;) {
        if (worst[t] <= eps)
            n++;
        else
            break;
    }
    return n;
}

// Compile-time arguments of the reconstruction compute kernel (recon_crt.cpp) that follow
// from the moduli set and the pass: C_S, C_NLIMB, C_IN_RESIDUE, C_NRP, C_NSMALL_FRAG,
// C_RAWMASK of recon_args.h. rp are the reciprocal fragments of the pass ([i*nrp + t]),
// limb3 comes from oz2_recon_limb3.
struct Oz2ReconCT {
    uint32_t S, NLIMB, IN_RESIDUE, NRP, NSMALL_FRAG, RAWMASK;
};
static inline Oz2ReconCT oz2_recon_ct(const Ozaki2Moduli& mo, const float* rp, uint32_t nrp, bool in_residue,
                                      bool limb3) {
    return {(uint32_t)mo.s,
            limb3 ? 3u : 2u,
            in_residue ? 1u : 0u,
            nrp,
            oz2_choose_small_tail(rp, nrp, mo.m.data(), (uint32_t)mo.s),
            oz2_recon_rawmask(mo)};
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

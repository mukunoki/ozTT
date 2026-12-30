// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "common/dram_margin.hpp"
#include "ozaki2/split.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// --- Digit products and composition coefficients ----------------------------------------
// Product j multiplies digit plane a_plane of A by digit plane b_plane of B (0 = l, 1 = h,
// 2 = s = h+l; relative to the first plane poff[] of the modulus); the composition
// multiplies it by coeff_lo and adds. coeff_hi is the same coefficient times 2^12
// (OZ2_COMPOSE_SPLIT), for the composition that takes the residue in two steps.
//   SQ/WIDE          (l,l), (h,l), (l,h)  (+ (h,h) for WIDE)
//   KAR              (l,l), (h,h), (s,s)
//   balanced n digits all (i,j); the terms with i+j >= n vanish when m divides q^n
// The planes and the coefficients come from this single enumeration; oz2_digit_prods and
// oz2_product_groups derive from it.
struct Oz2ProductTerm {
    int a_plane = 0, b_plane = 0;
    float coeff_lo = 0, coeff_hi = 0;  // both reduced modulo m
};

// Radix of the 2^12 split of the composition stage: the host coefficient
// coeff_hi = c*2^12 mod m and the kernel's hi = round(P/2^12) use the same value.
inline constexpr long OZ2_COMPOSE_SPLIT = 1L << OZ2_COMPOSE_SPLIT_BITS;

static inline uint32_t oz2_product_terms(int m, Oz2ProductTerm t[OZ2_MAXPROD], int dmax = 0, Oz2Ndig ndig = {}) {
    auto rm = [&](long v) {
        long r = v % m;
        return r < 0 ? r + m : r;
    };
    uint32_t k = 0;
    // Symmetric representative in (-m/2, m/2]: used for the coefficients of balanced n
    // digits and of Karatsuba with digits narrower than 15, to keep the sum of the
    // reduce-first composition, sum |c_j| (m/2+2), below 2^22. The other paths keep the
    // coefficients in [0, m).
    auto sm = [&](long v) {
        long r = rm(v);
        return r > m / 2 ? r - m : r;
    };
    if (const int n = oz2_bal_digits(m, dmax, ndig)) {  // balanced n digits: coefficients q^(i+j) mod m
        const long q = 2L * dmax + 1;
        const bool drop = (oz2_bal_cap(dmax, n) % m == 0);
        // A modulus that needs more digits than the path allows (oz2_bal_ndig returned
        // nmax+1; oz2_usable rejects it, so it is never selected) would write past t.
        const int nterm = drop ? n * (n + 1) / 2 : n * n;
        if (nterm > OZ2_MAXPROD)
            throw std::runtime_error("internal error: modulus " + std::to_string(m) + " with " + std::to_string(n) +
                                     " balanced digits needs " + std::to_string(nterm) +
                                     " digit products, more than the limit " + std::to_string(OZ2_MAXPROD));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                if (drop && i + j >= n) continue;
                long c = 1;
                for (int e = 0; e < i + j; ++e) c = rm(c * q);
                t[k++] = {i, j, (float)sm(c), (float)sm(c * OZ2_COMPOSE_SPLIT)};
            }
        return k;
    }
    const int mode = oz2_split_mode(m, dmax, ndig), q = oz2_digit_base(m, dmax, ndig);
    if (mode == OZ2_SPLIT_ONE) {  // one digit: (r,r) with coefficient 1
        t[k++] = {0, 0, 1.f, (float)rm(OZ2_COMPOSE_SPLIT)};
        return k;
    }
    if (mode == OZ2_SPLIT_KAR) {  // coefficients 1-B, B^2-B, B (-15, 240, 16 for radix 16)
        const long B = q;
        if (dmax && dmax < 15) {  // digits narrower than 15 (BFP4, radix 8): symmetric representatives
            const long c[3] = {sm(1 - B), sm(B * B - B), sm(B)};
            for (int j = 0; j < 3; ++j) t[k++] = {j, j, (float)c[j], (float)sm(c[j] * OZ2_COMPOSE_SPLIT)};
            return k;
        }
        const long c[3] = {rm(1 - B), rm(B * B - B), rm(B)};
        for (int j = 0; j < 3; ++j) t[k++] = {j, j, (float)c[j], (float)rm(c[j] * OZ2_COMPOSE_SPLIT)};
        return k;
    }
    // SQ/WIDE: coefficients 1, q, q [, q^2]
    const long c[4] = {rm(1), rm(q), rm(q), rm((long)q * q)};
    const int pa[4] = {0, 1, 0, 1}, pb[4] = {0, 0, 1, 1};
    const uint32_t n = (mode == OZ2_SPLIT_WIDE) ? 4u : 3u;
    for (uint32_t j = 0; j < n; ++j) t[k++] = {pa[j], pb[j], (float)c[j], (float)rm(c[j] * OZ2_COMPOSE_SPLIT)};
    return k;
}

// Number of digit products of modulus m: the length of the enumeration above (derived from
// it so that the count and the enumeration cannot diverge).
static inline int oz2_digit_prods(int m, int dmax = 0, Oz2Ndig ndig = {}) {
    Oz2ProductTerm t[OZ2_MAXPROD];
    return (int)oz2_product_terms(m, t, dmax, ndig);
}

// --- Concatenating digit products of equal weight along K into one GEMM ------------------
// The composition is D = sum_j c_j P_j (mod m) and c_j depends only on the weight i+j of
// the digit product (q^(i+j) for squares, wide moduli and balanced n digits). Products of
// equal weight may be added before the composition, and their sum
//     sum_{i+j=k} A_i B_j = [A_{i0} | A_{i0+1} | ...] * [B_{k-i0} ; B_{k-i0-1} ; ...]
// is one product of the digit planes of A placed side by side along K and the digit
// planes of B stacked along K in reverse order. The MAC count of the GEMM stage is the
// same; the number of outputs (and of planes the composition reads) drops.
// The slice writer lays the planes out accordingly (kernels/modslice_writer.cpp): within
// a modulus, A is concatenated along K in digit order (tile of row r, digit plane p,
// column c at r*(P*Kt) + p*Kt + c) and B is stacked in reverse (digit j at position
// np-1-j). Then the A digits i0..i0+g-1 of a group are contiguous and so are the B
// positions. The three Karatsuba products (weights 0, 2, 4) have distinct coefficients and
// are never grouped.
// Exactness: one output is the sum of g digit products, |sum| <= g*K*d^2, and it must stay
// an exact FP32 integer even after the modulus is added (so that the composition can
// reduce it first): g <= maxg, see oz2_maxg_for.
struct Oz2ProductGroup {
    int a0 = 0, b0 = 0, g = 1;  // digit planes a0..a0+g-1 of A (from poff of the modulus), positions b0..b0+g-1 of B
    float coeff_lo = 0, coeff_hi = 0;  // coefficient of the weight and its 2^12 multiple (both reduced modulo m)
};
// Groups of modulus m with at most maxg products per group; returns their number (0 if
// products of equal weight had different coefficients, which does not happen).
static inline uint32_t oz2_product_groups(int m, Oz2ProductGroup gr[OZ2_MAXPROD], int dmax, Oz2Ndig ndig, int maxg) {
    Oz2ProductTerm t[OZ2_MAXPROD];
    const uint32_t n = oz2_product_terms(m, t, dmax, ndig);
    const int np = oz2_digit_planes(m, dmax, ndig);
    uint32_t k = 0;
    // Per weight key = a+b: sort by a, then cut into runs of at most maxg consecutive a.
    for (int key = 0; key <= 2 * (np - 1); ++key) {
        int as[OZ2_MAXPROD];
        float lo = 0, hi = 0;
        int na = 0;
        for (uint32_t j = 0; j < n; ++j)
            if (t[j].a_plane + t[j].b_plane == key) {
                if (na && (t[j].coeff_lo != lo || t[j].coeff_hi != hi)) return 0;
                as[na++] = t[j].a_plane;
                lo = t[j].coeff_lo;
                hi = t[j].coeff_hi;
            }
        std::sort(as, as + na);
        for (int i = 0; i < na;) {
            int g = 1;
            while (i + g < na && g < maxg && as[i + g] == as[i] + g) ++g;
            gr[k].a0 = as[i];
            gr[k].b0 = np - 1 - (key - as[i]);
            gr[k].g = g;
            gr[k].coeff_lo = lo;
            gr[k].coeff_hi = hi;
            ++k;
            i += g;
        }
    }
    return k;
}
// Number of GEMM outputs of modulus m after concatenation.
static inline uint32_t oz2_nout(int m, int dmax, Oz2Ndig ndig, int maxg) {
    Oz2ProductGroup gr[OZ2_MAXPROD];
    return oz2_product_groups(m, gr, dmax, ndig, maxg);
}

// Bound on |output| of one group (the sum of g digit products): sum_t K*d(a0+t)*d(b), with
// the per-plane digit bounds (g*K*dmax^2 on paths where every plane has bound dmax). The B
// position b0+t holds digit np-1-(b0+t) because B is stacked in reverse.
static inline double oz2_group_bound(int m, const Oz2ProductGroup& g, double K, int dmax, Oz2Ndig ndig, int smax) {
    const int np = oz2_digit_planes(m, dmax, ndig);
    double sb = 0;
    for (int t = 0; t < g.g; ++t)
        sb += K * oz2_plane_bound(m, g.a0 + t, dmax, ndig, smax) *
              oz2_plane_bound(m, np - 1 - (g.b0 + t), dmax, ndig, smax);
    return sb;
}

// Concatenation bound: the largest g >= 1 such that g*K*d_l*d_h plus the modulus `cap`
// stays within the exact FP32 integers (2^24), which leaves room for the composition to
// reduce modulo m first. d_l, d_h are the digit bounds of the low and high plane (with
// two digits only the weight-1 products l*h are grouped). The caller chooses `cap`: the
// modulus cap while candidates are still being compared, the largest selected modulus for
// the final set. One-digit moduli are not concatenated; the caller uses 1 for them.
static inline int oz2_maxg_for(int m, uint32_t K, int cap, int dmax, Oz2Ndig ndig, int smax) {
    const double pb = (double)oz2_plane_bound(m, 0, dmax, ndig, smax) *
                      oz2_plane_bound(m, std::min(1, oz2_digit_planes(m, dmax, ndig) - 1), dmax, ndig, smax);
    return std::max(1, (int)std::floor((std::ldexp(1.0, 24) - cap) / ((double)K * pb)));
}

// --- Planes of the composition stage and the DRAM estimate of the stage-time model ---------
// The composition stage reads the GEMM outputs of one modulus at a time, so the number of
// product planes is the largest output count mx of a modulus (one-digit moduli bypass the
// stage and do not count; no composed modulus means no planes). The minimum
// OZ2_COMPOSE_MIN keeps the plane count and the circular-buffer depth of the stage the
// same when concatenation leaves 2 outputs. When mx exceeds OZ2_COMPOSE_NOSPLIT_MAX
// (balanced 5 digits without concatenation: 25 outputs per modulus), the outputs are
// processed in chunks of OZ2_COMPOSE_CHUNK and planes for the partial sums are added.
inline constexpr uint32_t OZ2_COMPOSE_MIN = 3;
inline constexpr uint32_t OZ2_COMPOSE_NOSPLIT_MAX = 12;
inline constexpr uint32_t OZ2_COMPOSE_CHUNK = 5;  // a common divisor of 15 and 25
struct Oz2ComposePlan {
    uint32_t max_nout = 0;  // largest group before chunking, including the minimum depth
    uint32_t chunk = 0;     // outputs composed at once (0: nothing is composed)
    uint32_t planes = 0;    // planes to allocate (chunk product planes + partial sums)
};
// mx: largest output count of a composed modulus.
constexpr Oz2ComposePlan oz2_compose_plan(bool composes, uint32_t mx) {
    Oz2ComposePlan p;
    if (!composes) return p;
    const uint32_t max_nout = mx > OZ2_COMPOSE_MIN ? mx : OZ2_COMPOSE_MIN;
    p.max_nout = max_nout;
    p.chunk = max_nout > OZ2_COMPOSE_NOSPLIT_MAX ? OZ2_COMPOSE_CHUNK : max_nout;
    p.planes = p.chunk < max_nout ? p.chunk + (max_nout + p.chunk - 1) / p.chunk : max_nout;
    return p;
}

// DRAM [bytes] still to be allocated once the FP64 operands are on the device, as assumed
// by the stage-time model (awe.hpp): P is one digit plane of A plus one of B, out one
// output plane, F the FP64 operands, and Q = (composition planes + S residue planes) * out
// the product buffers. The model assumes the FP64 operands are released after slicing
// before Q is allocated: nplane*P + max(0, Q - F) + margin. All values are integers below
// 2^53, so double arithmetic is exact. The run-time band planning (plan_bands in plan.hpp)
// counts differently: it keeps the operands resident.
inline constexpr double OZ2_DRAM_MARGIN = (double)OZ_DRAM_MARGIN_BYTES;
constexpr double oz2_dram_one_group(double nplane, double P, double compose_planes, double S, double out, double F) {
    const double Q = (compose_planes + S) * out;
    return nplane * P + (Q > F ? Q - F : 0.0) + OZ2_DRAM_MARGIN;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

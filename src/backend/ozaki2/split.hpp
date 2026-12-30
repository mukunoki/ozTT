// SPDX-License-Identifier: Apache-2.0
#pragma once
// A residue modulo m does not fit the exact integer range of most GEMM formats, so the
// slicing stage splits it into small balanced digits, the GEMM stage multiplies digit
// planes, and the composition stage adds the digit partial products with weights and
// reduces modulo m. See products.hpp for the product weights and grouping.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>
#include "ozaki2/routes.hpp"
#include "ozaki2/kernels/digit_limits.h"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// --- Splitting methods (A)-(F) ---------------------------------------------------------
// A residue r is split into digits and r_a*r_b is assembled from GEMMs of digit planes.
// The digits stay in the set the path allows: |digit| <= d for the dense sets, plus the
// even integers up to 2d for the sparse set of FP8 (E). The text uses FP8 (d = 16); BF16,
// FP16, TF32 and BFP8 have d = 32 (BF16, FP16, BFP8 also use (F)), BFP4 has d = 7 ((B) with
// radix 8, (D) with 3 digits), BFP2 has d = 1 and uses (D).
//
// (A) OZ2_SPLIT_SQ    square modulus m = q^2: balanced digits by rounding to nearest;
//       2 planes, 3 products.
//         h = round(r/q),  l = r - q*h      (|l| <= q/2, |h| <= round((m/2)/q))
//       q^2 = 0 (mod m), so the high*high term vanishes:
//         r_a*r_b = q*(h_a l_b + l_a h_b) + l_a l_b   (mod m)
// (B) OZ2_SPLIT_KAR   non-square modulus: Karatsuba with radix B (16 for paths with
//       d >= 16, d+1 = 8 for BFP4; oz2_kar_base); 3 planes, 3 products. For B = 16:
//         h = sign(r)*ceil(|r|/16),  l = r - 16*h,  s = h + l
//       Rounding up makes h and l have opposite signs, so |h|, |l|, |s| all stay within
//       16 (rounding to nearest lets |h+l| reach 24, outside the exact integers of e4m3).
//         r_a*r_b = 256*HH + 16*(SS - HH - LL) + LL
//       The digits fit when ceil((m/2)/16) <= 16, i.e. m <= 513.
// (C) OZ2_SPLIT_WIDE  non-square modulus above 513: balanced digits by rounding to nearest
//       with q ~ sqrt(m); 2 planes, 4 products (high*high does not vanish):
//         r_a*r_b = q^2*HH + q*(HL+LH) + LL   (mod m)
//       Appears through the reselection of the last two moduli and the stage-time model;
//       without it the reselection candidates shrink to m <= 513 and one more modulus is
//       needed.
// (D) OZ2_SPLIT_BAL   balanced n digits (n = 1..5; the slicer receives n per modulus):
//       r = sum_j x_j q^j with q = 2d+1 and |x_j| <= d; n planes and n^2 products
//       (n(n+1)/2 when m divides q^n, because the terms with i+j >= n vanish). The
//       composition is D = sum_{i,j} q^(i+j) P_ij. BFP2 carries every modulus this way
//       with the smallest n (oz2_bal_ndig); BFP4 carries 225 < m <= 3375 with 3 digits.
// (E) OZ2_SPLIT_SQS   square modulus m = q^2 with sparse digits (odd q, 33 < q <= |S|;
//       q <= 49 for the set S_32 of FP8); 2 planes, 3 products, products and composition
//       as in (A). Only the digits differ: they are taken from
//       S = {|x| <= 16} + {even x : 16 < |x| <= 32}, the integers e4m3 represents exactly
//       (covering the residues with a non-contiguous set of exactly representable
//       integers follows arXiv:2608.06812). |S| = 49, and for odd q <= 49 S contains a complete residue system modulo q (the
//       odd residues 17..q-18 are covered by negated even values).
//         h0 = round(r/q),  t = r - q*h0                       (as (A); |t| <= (q-1)/2)
//         if t is odd and |t| >= 17:   l = t - sgn(t)*q, h1 = h0 + sgn(t)   (r = l + q*h1)
//         otherwise                    l = t, h1 = h0
//         if h1 is odd and |h1| >= 17: h = h1 - sgn(h1)*q   (q*h = q*h1 mod q^2)
//         otherwise                    h = h1
//       An odd |t| >= 17 becomes the even value q - |t| <= q - 17 <= 32, likewise h, so
//       l, h are in S and r = l + q*h (mod q^2). The per-modulus digit bounds are counted
//       by oz2_sqs_bounds.
// (F) OZ2_SPLIT_ONE   one digit (paths with Oz2Ndig::one): a small modulus whose residues
//       all fit the digit bound (|r| <= d) is one digit plane and one product. Its
//       composition would be a single term with coefficient 1, so the GEMM output goes
//       straight to the residue plane and the reconstruction reduces it modulo m (RAWMASK).
enum {
    OZ2_SPLIT_SQ = 0,
    OZ2_SPLIT_KAR = 1,
    OZ2_SPLIT_WIDE = 2,
    OZ2_SPLIT_BAL = 3,
    OZ2_SPLIT_SQS = 4,
    OZ2_SPLIT_ONE = 5
};

// Digit-making mode of the slicer kernel (Oz2XMode in digit_limits.h) for a splitting
// method. (A) and (C) are the same procedure for the slicer. An unknown method returns
// OZ2_XMODE_COUNT so that the caller stops instead of falling into a default branch.
constexpr Oz2XMode oz2_xmode(int split_mode) {
    switch (split_mode) {
    case OZ2_SPLIT_SQ:
    case OZ2_SPLIT_WIDE: return OZ2_XMODE_RND;
    case OZ2_SPLIT_KAR: return OZ2_XMODE_KAR;
    case OZ2_SPLIT_SQS: return OZ2_XMODE_SQS;
    case OZ2_SPLIT_BAL: return OZ2_XMODE_BAL;
    case OZ2_SPLIT_ONE: return OZ2_XMODE_ONE;
    }
    return OZ2_XMODE_COUNT;
}
static_assert(oz2_xmode(OZ2_SPLIT_SQ) == OZ2_XMODE_RND && oz2_xmode(OZ2_SPLIT_WIDE) == OZ2_XMODE_RND &&
                  oz2_xmode(OZ2_SPLIT_KAR) == OZ2_XMODE_KAR && oz2_xmode(OZ2_SPLIT_SQS) == OZ2_XMODE_SQS &&
                  oz2_xmode(OZ2_SPLIT_BAL) == OZ2_XMODE_BAL && oz2_xmode(OZ2_SPLIT_ONE) == OZ2_XMODE_ONE,
              "mapping from the splitting method of a modulus to the digit-making mode of the slicer");

// --- Sparse digits ((E), e4m3 of FP8) ----------------------------------------------------
// Whether e4m3 represents the integer v exactly (at most 4 significant bits).
static inline bool oz2_e4m3_int(long v) {
    if (v < 0) v = -v;
    if (v == 0) return true;
    int e = 0;
    for (long x = v; x; x >>= 1) ++e;
    return e <= 4 || (v % (1L << (e - 4))) == 0;
}

// Digit set S_smax = { x exactly representable in e4m3 : |x| <= smax }.
static inline bool oz2_in_sparse(long x, int smax) { return (x < 0 ? -x : x) <= smax && oz2_e4m3_int(x); }

// Whether S_smax contains a complete residue system modulo q (q <= 2*smax+1 is necessary).
static inline bool oz2_sparse_covers_count(int q, int smax) {
    std::vector<char> hit(q, 0);
    int n = 0;
    for (int x = -smax; x <= smax; ++x)
        if (oz2_in_sparse(x, smax)) {
            const int r = ((x % q) + q) % q;
            if (!hit[r]) {
                hit[r] = 1;
                ++n;
            }
        }
    return n == q;
}
// The moduli selection asks this many times; for smax, q <= 128 the answers come from a
// table built once (on first use, thread-safe).
static inline bool oz2_sparse_covers(int q, int smax) {
    if (q <= 0 || smax <= 0) return false;
    if (q > 2 * smax + 1) return false;
    if (smax <= 128 && q <= 128) {
        static const std::vector<char> table = [] {  // [smax*129 + q]
            std::vector<char> t((size_t)129 * 129, 0);
            for (int s = 1; s <= 128; ++s)
                for (int qq = 1; qq <= std::min(128, 2 * s + 1); ++qq)
                    t[(size_t)s * 129 + qq] = oz2_sparse_covers_count(qq, s);
            return t;
        }();
        return table[(size_t)smax * 129 + q] != 0;
    }
    return oz2_sparse_covers_count(q, smax);
}

// The digits of (E) in integer arithmetic. r is a residue modulo q^2 (|r| <= floor(q^2/2)+1
// is assumed), q is odd.
static inline void oz2_sqs_split(long r, int q, long& l, long& h) {
    // h0 = round(r/q); q is odd, so r/q is never a half-integer and there are no ties.
    long h0 = (2 * r + (r >= 0 ? q : -q)) / (2 * q);
    long t = r - (long)q * h0;
    const long st = t > 0 ? 1 : (t < 0 ? -1 : 0);
    if ((t & 1) && (t >= 17 || t <= -17)) {
        t -= st * q;
        h0 += st;
    }
    const long sh = h0 > 0 ? 1 : (h0 < 0 ? -1 : 0);
    if ((h0 & 1) && (h0 >= 17 || h0 <= -17)) h0 -= sh * q;
    l = t;
    h = h0;
}

// Digit bounds of (E): the largest |l| and |h| over all |r| <= floor(m/2)+1 (the last
// ModRound of the slicer may exceed the symmetric range by 1 for large moduli).
static inline void oz2_sqs_bounds_count(int q, int& dl, int& dh) {
    const long m = (long)q * q, R = m / 2 + 1;
    dl = dh = 0;
    for (long r = -R; r <= R; ++r) {
        long l, h;
        oz2_sqs_split(r, q, l, h);
        dl = std::max<int>(dl, (int)(l < 0 ? -l : l));
        dh = std::max<int>(dh, (int)(h < 0 ? -h : h));
    }
}
// The moduli reselection asks for the same q many times; for q <= 64 the bounds come from
// a table built once (on first use, thread-safe).
static inline void oz2_sqs_bounds(int q, int& dl, int& dh) {
    if (q > 0 && q <= 64) {
        static const std::vector<std::pair<int, int>> table = [] {
            std::vector<std::pair<int, int>> t(65, {0, 0});
            for (int qq = 1; qq <= 64; ++qq) oz2_sqs_bounds_count(qq, t[qq].first, t[qq].second);
            return t;
        }();
        dl = table[q].first;
        dh = table[q].second;
        return;
    }
    oz2_sqs_bounds_count(q, dl, dh);
}

// --- Digit bounds per method ---------------------------------------------------------------
// Largest modulus that ndig balanced digits reach: q^ndig with q = 2*dmax+1.
static inline long oz2_bal_cap(int dmax, int ndig) {
    long q = 2L * dmax + 1, c = 1;
    for (int i = 0; i < ndig; ++i) c *= q;
    return c;
}

// Analytic bound on |r| returned by the last ModRound of the slicer (oz2_residue in
// kernels/digits.h): |r| <= m/2 + |S|*2^-23, where S is the input of that ModRound. With
// 3 digits |S| <= D0 + floor(m/2)(c0+c1); with 4 digits the sum is reduced once before the
// d3 term, so |S| <= m/2+2 + floor(m/2)*c2 (c_j = 2^(20(j+1)) mod m); 5 digits have the same
// last input as 4. D0 = 2^19 + 2^16 + 1 bounds the lowest digit d0: each digit-making step
// rounds only the high limb of a triple-float T, and the part below it is at most 2^-4
// (both the high limb and the rest are below 2^20), so the next step sees
// |T'| <= 2^20 (1/2 + 2^-4) = 2^19 + 2^16 and its rounded digit is at most 2^19 + 2^16 + 1.
// Used where a digit bound is counted from this value (radix-B Karatsuba, the digit count
// of balanced n digits, one-digit moduli, the per-plane bounds of oz2_plane_bound);
// oz2_digit_bound_rnd and oz2_digit_bound_kar count with floor(m/2). The analysis is for
// radix-2^20 digits.
static_assert(OZ2_DIGIT_BITS == 20, "D0 and the residue bound of oz2_resid_bound are derived for radix-2^20 digits");
static inline long oz2_resid_bound(int m) {
    long c0 = 1 % m, c1, c2;
    for (int i = 0; i < OZ2_DIGIT_BITS; ++i) c0 = (c0 * 2) % m;
    c1 = (c0 * c0) % m;
    c2 = (c1 * c0) % m;
    const double u = std::ldexp(1.0, -23) * (1.0 + std::ldexp(1.0, -23));
    const double D0 = 524288.0 + 65536.0 + 1.0;
    const double S3 = D0 + (double)(m / 2) * (double)(c0 + c1);
    const double S4 = m / 2.0 + 2.0 + (double)(m / 2) * (double)c2;
    const double e = std::max(S3, S4) * u;
    return std::min<long>((long)std::floor(m / 2.0 + e), m / 2 + 1);
}

// Number of balanced digits of a modulus: the smallest n in 1..nmax with m <= q^n and
// |r| <= (q^n-1)/2; nmax+1 if none.
static inline int oz2_bal_ndig(int m, int dmax, int nmax) {
    const long R = oz2_resid_bound(m);
    for (int n = 1; n <= nmax; ++n) {
        const long c = oz2_bal_cap(dmax, n);
        if (m <= c && 2 * R + 1 <= c) return n;
    }
    return nmax + 1;
}

// Digit bound of methods (A)/(C) with radix q.
static inline int oz2_digit_bound_rnd(int m, int q) {
    int rs = m / 2;            // bound on the symmetric residue
    int h = (rs + q / 2) / q;  // bound on round(rs/q)
    return std::max(h, q / 2);
}
// Digit bound of method (B) with radix 16.
static inline int oz2_digit_bound_kar(int m) {
    int rs = m / 2;
    int h = (rs + 15) / 16;  // |h| <= ceil((m/2)/16)
    // |l| <= 15 for every m (h is rounded up, so l has the opposite sign and stays below
    // 16), and |s| = |h+l| <= max(|h|,|l|) for the same reason. For small m |l| exceeds
    // |h|, hence the max.
    return std::max(h, 15);
}

// Radix-B Karatsuba (rounding up): |h| <= ceil(R/B), |l| <= B-1, |s| <= max of the two,
// with R = oz2_resid_bound. Paths with digits narrower than 15 (BFP4, d = 7) use
// B = d+1 = 8 (m <= 2d(d+1)+1 = 113); the others use the radix-16 bound above.
static inline int oz2_kar_base(int dmax) { return (dmax && dmax < 15) ? dmax + 1 : 16; }
static inline int oz2_digit_bound_kar_b(int m, int B) {
    const long R = oz2_resid_bound(m);
    return std::max<int>((int)((R + B - 1) / B), B - 1);
}
// floor(sqrt(m))
static inline int oz2_isqrt(int m) {
    int r = (int)std::sqrt((double)m);
    while ((long)(r + 1) * (r + 1) <= m) ++r;
    while ((long)r * r > m) --r;
    return r;
}
// sqrt(m) if m is a square, otherwise 0.
static inline int oz2_is_square(int m) {
    const int r = oz2_isqrt(m);
    return ((long)r * r == m) ? r : 0;
}

// Radix of the balanced digits by rounding to nearest: the q near sqrt(m) that minimizes
// the digit bound.
static inline int oz2_digit_base_rnd(int m) {
    const int r = oz2_isqrt(m);
    int best = r + 1, bb = oz2_digit_bound_rnd(m, r + 1);
    for (int qq = r; qq <= r + 3; ++qq) {
        int v = oz2_digit_bound_rnd(m, qq);
        if (v < bb) {
            bb = v;
            best = qq;
        }
    }
    return best;
}

// Splitting method of modulus m. dmax is the digit bound of the path. With a nonzero smax
// (sparse digit bound) a square of odd q that dense digits cannot carry becomes (E);
// its products, planes and composition equal those of (A), so the functions that count
// them (oz2_product_terms, ...) do not take smax and treat it as (A). Only oz2_usable,
// oz2_plane_bound and the mode passed to the slicer distinguish (E).
// Radix-16 Karatsuba has digits up to 15, so paths with narrower digits (BFP4, d = 7)
// cannot use it; there a square whose digits do not fit is handled like a non-square:
// radix d+1 Karatsuba (m <= 113), then two balanced digits (up to 225), then three
// balanced digits (radix 2d+1 = 15, m <= 3375).
static inline int oz2_split_mode(int m, int dmax = 0, Oz2Ndig ndig = {}, int smax = 0) {
    if (ndig.n > 2) return OZ2_SPLIT_BAL;
    if (ndig.one && dmax && oz2_resid_bound(m) <= dmax) return OZ2_SPLIT_ONE;
    const bool narrow = dmax && dmax < 15;
    if (const int q = oz2_is_square(m)) {
        if (smax && dmax && oz2_digit_bound_rnd(m, q) > dmax && (q & 1) && oz2_sparse_covers(q, smax))
            return OZ2_SPLIT_SQS;
        if (!narrow || oz2_digit_bound_rnd(m, q) <= dmax) return OZ2_SPLIT_SQ;
    }
    if (narrow) {
        if (oz2_digit_bound_kar_b(m, oz2_kar_base(dmax)) <= dmax) return OZ2_SPLIT_KAR;
        if (oz2_digit_bound_rnd(m, oz2_digit_base_rnd(m)) <= dmax) return OZ2_SPLIT_WIDE;
        if (oz2_bal_ndig(m, dmax, 3) <= 3) return OZ2_SPLIT_BAL;
        return OZ2_SPLIT_WIDE;  // not carriable (oz2_usable rejects it)
    }
    const int kcap = dmax ? std::min(16, dmax) : 16;
    if (oz2_digit_bound_kar(m) <= kcap) return OZ2_SPLIT_KAR;
    return OZ2_SPLIT_WIDE;
}

// Number of balanced digits of a modulus carried by (D) (per modulus for BFP2, 3 on the
// two-digit paths); 0 for the other methods.
static inline int oz2_bal_digits(int m, int dmax, Oz2Ndig ndig) {
    if (ndig.n > 2) return oz2_bal_ndig(m, dmax, ndig.n);
    return oz2_split_mode(m, dmax, ndig) == OZ2_SPLIT_BAL ? 3 : 0;
}
// Radix of the digits of modulus m (1 for a one-digit modulus; 0 marks the INT8 path).
static inline int oz2_digit_base(int m, int dmax = 0, Oz2Ndig ndig = {}) {
    if (ndig.n > 2) return 2 * dmax + 1;
    const int mode = oz2_split_mode(m, dmax, ndig);
    if (mode == OZ2_SPLIT_ONE) return 1;
    if (mode == OZ2_SPLIT_BAL) return 2 * dmax + 1;
    if (mode == OZ2_SPLIT_SQ) return oz2_is_square(m);
    return (mode == OZ2_SPLIT_KAR) ? oz2_kar_base(dmax) : oz2_digit_base_rnd(m);
}
// Bound on the dense digits of modulus m. A balanced-digit modulus that needs more digits
// than the path allows returns dmax+1 so that oz2_usable rejects it.
static inline int oz2_digit_bound(int m, int dmax = 0, Oz2Ndig ndig = {}) {
    if (ndig.n > 2) return (oz2_bal_ndig(m, dmax, ndig.n) <= ndig.n) ? dmax : dmax + 1;
    int mode = oz2_split_mode(m, dmax, ndig);
    if (mode == OZ2_SPLIT_ONE) return (int)oz2_resid_bound(m);
    if (mode == OZ2_SPLIT_BAL) return (oz2_bal_ndig(m, dmax, 3) <= 3) ? dmax : dmax + 1;
    if (mode == OZ2_SPLIT_KAR)
        return (dmax && dmax < 15) ? oz2_digit_bound_kar_b(m, oz2_kar_base(dmax)) : oz2_digit_bound_kar(m);
    return oz2_digit_bound_rnd(m, oz2_digit_base(m, dmax, ndig));
}

// Whether the path can carry modulus m: its dense digits fit dmax, or it is carried with
// sparse digits (E). Always true without digit splitting (dmax = 0; the caller checks the
// modulus cap).
static inline bool oz2_usable(int m, int dmax, Oz2Ndig ndig, int smax) {
    if (!dmax) return true;
    if (oz2_split_mode(m, dmax, ndig, smax) == OZ2_SPLIT_SQS) return true;
    return oz2_digit_bound(m, dmax, ndig) <= dmax;
}

// Bound on |digit| in digit plane `plane` of modulus m (0 = l, 1 = h, 2 = s). It feeds the
// bounds on sums of digit products (concatenation bound, composition and accumulation
// conditions). Paths without sparse digits and without one-digit moduli return the
// path-wide dmax. The sparse path (FP8) is evaluated per modulus: the counted maxima of l
// and h for (E), oz2_digit_bound (<= 16) otherwise.
static inline int oz2_plane_bound(int m, int plane, int dmax, Oz2Ndig ndig, int smax) {
    // Paths that mix in one-digit moduli are evaluated per digit plane, with the residue
    // bound oz2_resid_bound: R for one digit; q/2 (low) and round(R/q) (high) for squares
    // and wide moduli; 15, ceil(R/16) and their maximum for Karatsuba.
    if (ndig.one && !smax) {
        const int mode = oz2_split_mode(m, dmax, ndig), R = (int)oz2_resid_bound(m);
        if (mode == OZ2_SPLIT_ONE) return R;
        if (mode == OZ2_SPLIT_KAR) {
            const int h = (R + 15) / 16;
            return plane == 0 ? 15 : (plane == 1 ? h : std::max(h, 15));
        }
        const int q = oz2_digit_base(m, dmax, ndig);
        return plane == 0 ? q / 2 : (R + q / 2) / q;
    }
    if (!smax) return dmax;
    if (oz2_split_mode(m, dmax, ndig, smax) == OZ2_SPLIT_SQS) {
        int dl, dh;
        oz2_sqs_bounds(oz2_is_square(m), dl, dh);
        return plane == 0 ? dl : dh;
    }
    return oz2_digit_bound(m, dmax, ndig);
}

// Number of digit planes that carry modulus m.
static inline int oz2_digit_planes(int m, int dmax = 0, Oz2Ndig ndig = {}) {
    if (const int n = oz2_bal_digits(m, dmax, ndig)) return n;
    const int mode = oz2_split_mode(m, dmax, ndig);
    if (mode == OZ2_SPLIT_ONE) return 1;
    return mode == OZ2_SPLIT_KAR ? 3 : 2;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

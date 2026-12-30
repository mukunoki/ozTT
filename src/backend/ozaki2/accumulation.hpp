// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include "common/kernels/gemm_compute_args.h"
#include "ozaki2/candidates.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// Record a failed accumulation condition (clears ok and acc_ok).
static inline void oz2_acc_fail(Ozaki2Moduli& o, const char* why, int mm, int dd, double v) {
    o.acc_fails.push_back({why, mm, dd, v});
    o.ok = o.acc_ok = false;
}

// Accumulation conditions (those of the composition stage are in oz2_plan_concat). Every
// failed condition is recorded in acc_fails so that the error message can name the cause.
//   INT8: for each modulus the GEMM output bound K*floor(m/2)^2 must fit the magnitude
//     2^acc_bits - 1 of a sign-magnitude int32. This repeats the condition behind m_cap in
//     integer arithmetic for every selected modulus, whatever step selected it.
//   Digit formats: the GEMM accumulates digit products in FP32, so |sum| <= K*d^2 must
//     stay within the exact integers, 2^24 (2^24 itself is representable). d is the path
//     bound digit_max, or, on the paths with sparse digits or one-digit moduli, the largest
//     per-plane bound (oz2_plane_bound) of the selected set.
//   One-digit moduli bypass the composition: the reconstruction reduces the GEMM output P
//     (|P| <= K*R^2, R = oz2_resid_bound) modulo m with one ModRound. The residue class is
//     preserved only if the rounded quotient times the modulus is exact in FP32, which
//     needs |P| + m <= 2^24 (the same margin as the reduce-first composition).
static inline void oz2_check_accumulation(Ozaki2Moduli& o, const Oz2SelRoute& R) {
    const uint32_t K = R.K;
    const int digit_max = R.digit_max, smax = R.smax;
    const Oz2Ndig ndig = R.ndig;
    if (!digit_max)
        for (int mm : o.m)
            if (!oz2_int8_fits(K, mm, R.acc_bits))
                oz2_acc_fail(o, "int8", mm, 0, (double)K * (double)(mm / 2) * (double)(mm / 2));
    auto pbound = [&](int mm, int plane) { return oz2_plane_bound(mm, plane, digit_max, ndig, smax); };
    int deff = digit_max;
    if (smax || ndig.one) {
        deff = 0;
        for (int mm : o.m)
            for (int pl = 0; pl < oz2_digit_planes(mm, digit_max, ndig); ++pl) deff = std::max(deff, pbound(mm, pl));
    }
    if (digit_max && (double)K * deff * deff > std::ldexp(1.0, 24))
        oz2_acc_fail(o, "digit", 0, deff, (double)K * deff * deff);
    if (digit_max && ndig.one)
        for (int mm : o.m)
            if (oz2_split_mode(mm, digit_max, ndig, smax) == OZ2_SPLIT_ONE) {
                const double Rb = (double)oz2_resid_bound(mm);
                if ((double)K * Rb * Rb + mm > std::ldexp(1.0, 24))
                    oz2_acc_fail(o, "one", mm, (int)Rb, (double)K * Rb * Rb + mm);
            }
}

// The second cross product accumulates into a reduced first product.
static inline double oz2_mid_fold_bound(int m, uint32_t K, int dmax, Oz2Ndig ndig, int smax = 0) {
    return (double)K * oz2_plane_bound(m, 0, dmax, ndig, smax) * oz2_plane_bound(m, 1, dmax, ndig, smax) + (m / 2 + 2);
}

// Concatenation bounds (maxg_m per modulus, maxg overall) and the method and conditions of
// the composition stage (kernels/compose.cpp). The stage has two methods; in both the sum
// that enters the last ModRound must stay below 2^22, the range in which ModRound returns
// the correct symmetric residue. The coefficients differ widely between moduli, so the
// sums are evaluated with the actual coefficients.
//   fold_first  reduce each GEMM output P_j modulo m first, then apply the coefficient
//               c_j. This needs P_j plus the modulus within the exact FP32 integers, 2^24
//               (P_j < 2^24 alone is not enough: the rounded quotient times the modulus
//               reaches |P_j| + m/2, and if that is rounded the residue class changes).
//               After the reduction |t_j| <= m/2+2, so the sum is (sum |c_j|)(m/2+2).
//   2^12 split  used only when the above fails: P_j is split into a high part h_j and a
//               low part l_j with radix 2^12 (OZ2_COMPOSE_SPLIT) and the coefficients
//               A_j = c_j*2^12 mod m, B_j = c_j mod m are applied. h_j is rounded to
//               nearest, so |h_j| <= floor(Pmax/2^12 + 1/2) with Pmax the bound of one
//               output (oz2_group_bound), and |l_j| <= 2^11.
// Concatenation (oz2_product_groups in products.hpp): g digit products are merged while
// g*K*d^2 plus the modulus stays within 2^24. If the merged outputs break the conditions
// of the composition, the check is repeated without concatenation (maxg = 1). On the
// paths with sparse digits or one-digit moduli the bound is per modulus (oz2_maxg_for with
// the per-plane digit bounds); one-digit moduli are never concatenated.
static inline void oz2_plan_concat(Ozaki2Moduli& o, const Oz2SelRoute& R) {
    const uint32_t K = R.K;
    const int digit_max = R.digit_max, smax = R.smax;
    const Oz2Ndig ndig = R.ndig;
    int mmax = 0;
    for (int mm : o.m) mmax = std::max(mmax, mm);
    o.maxg_m.assign(o.s, 1);
    o.mid_fold.assign(o.s, 0);
    if (digit_max)
        for (int i = 0; i < o.s; ++i) {
            // A one-digit modulus has a single product and nothing to concatenate; keep 1
            // (a larger value would make it decide maxg and switch the slice planes to
            // the concatenated layout for nothing).
            if (oz2_split_mode(o.m[i], digit_max, ndig, smax) == OZ2_SPLIT_ONE) continue;

            o.maxg_m[i] = oz2_maxg_for(o.m[i], K, mmax, digit_max, ndig, smax);
        }
    auto sync_maxg = [&]() {
        o.maxg = 1;
        for (int g : o.maxg_m) o.maxg = std::max(o.maxg, g);
    };
    sync_maxg();
    if (!digit_max) return;
    auto group_bound = [&](int mm, const Oz2ProductGroup& g) {
        return oz2_group_bound(mm, g, (double)K, digit_max, ndig, smax);
    };
    // Sum bound of modulus i: (sum |c|)(m/2+2) with fold_first, the bound of the 2^12 split
    // otherwise. One term per GEMM output after concatenation.
    auto compose_sum = [&](int i, bool fold) {
        const int mm = o.m[i];
        Oz2ProductGroup gr[OZ2_MAXPROD];
        const uint32_t ng = oz2_product_groups(mm, gr, digit_max, ndig, o.maxg_m[i]);
        double sum = 0;
        // The coefficients are in [0, m) or symmetric representatives; count magnitudes.
        for (uint32_t j = 0; j < ng; ++j)
            sum += fold ? std::fabs((double)gr[j].coeff_lo) * ((double)mm / 2.0 + 2.0)
                        : std::floor(group_bound(mm, gr[j]) / (double)OZ2_COMPOSE_SPLIT + 0.5) *
                                  std::fabs((double)gr[j].coeff_hi) +
                              (double)(OZ2_COMPOSE_SPLIT / 2) * std::fabs((double)gr[j].coeff_lo);
        return sum;
    };
    // Largest bound of one output of modulus i.
    auto gbound_of = [&](int i) {
        Oz2ProductGroup gr[OZ2_MAXPROD];
        const uint32_t ng = oz2_product_groups(o.m[i], gr, digit_max, ndig, o.maxg_m[i]);
        double gmax = 0;
        for (uint32_t j = 0; j < ng; ++j) gmax = std::max(gmax, group_bound(o.m[i], gr[j]));
        return gmax;
    };
    // Check with concatenation; if that fails, drop the concatenation (all maxg_m = 1) and
    // check once more. The second attempt has maxg = 1 and cannot retry.
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool can_fold = true, grouped_ok = true;
        for (int i = 0; i < o.s; ++i) {
            const int mm = o.m[i];
            if (oz2_nout(mm, digit_max, ndig, o.maxg_m[i]) == 0) grouped_ok = false;
            if (gbound_of(i) + mm > std::ldexp(1.0, 24) || compose_sum(i, true) >= std::ldexp(1.0, 22))
                can_fold = false;
        }
        if (o.maxg > 1 && (!can_fold || !grouped_ok)) {
            o.maxg_m.assign(o.s, 1);
            sync_maxg();
            continue;
        }
        o.fold_first = can_fold;
        if (!can_fold)
            for (int i = 0; i < o.s; ++i)
                if (const double cs = compose_sum(i, false); cs >= std::ldexp(1.0, 22))
                    oz2_acc_fail(o, "compose", o.m[i], 0, cs);
        break;
    }
    if (!o.ok || !o.fold_first) return;
    for (int i = 0; i < o.s; ++i) {
        const int m = o.m[i];
        const int mode = oz2_split_mode(m, digit_max, ndig, smax);
        if (o.maxg_m[i] != 1 || (mode != OZ2_SPLIT_SQ && mode != OZ2_SPLIT_SQS)) continue;
        if (m < 5 || (m % 2 == 0 && (m & (m - 1)) != 0)) continue;
        if (oz2_mid_fold_bound(m, K, digit_max, ndig, smax) + m > (1 << 24)) continue;
        o.mid_fold[i] = 1;
        o.maxg_m[i] = 2;
    }
    sync_maxg();
}

// Per modulus: radix and method of the digit splitting and the first digit plane; in
// total: matrix products, digit planes and GEMM outputs after concatenation. The method
// records sparse digits (SQS) separately: the slicer needs it, while products and planes
// equal those of SQ.
static inline void oz2_layout(Ozaki2Moduli& o, const Oz2SelRoute& R) {
    const int digit_max = R.digit_max, smax = R.smax;
    const Oz2Ndig ndig = R.ndig;
    o.nprod = 0;
    o.nplane = 0;
    o.nout = 0;
    for (int i = 0; i < o.s; ++i) {
        const int mm = o.m[i];
        int qq = digit_max ? oz2_digit_base(mm, digit_max, ndig) : 0;
        int md = digit_max ? oz2_split_mode(mm, digit_max, ndig, smax) : OZ2_SPLIT_SQ;
        o.q.push_back(qq);
        o.mode.push_back(md);
        o.poff.push_back(o.nplane);
        o.nplane += digit_max ? oz2_digit_planes(mm, digit_max, ndig) : 1;
        o.nprod += R.nprod(mm);
        o.nout += digit_max ? (int)oz2_nout(mm, digit_max, ndig, o.maxg_m[i]) : 1;
    }
}

// Fuse the radix recurrence only when its group order and exact accumulation
// bounds agree with the hardware kernel. Otherwise keep the separate composition.
static inline void oz2_plan_horner(Ozaki2Moduli& mo, const Oz2SelRoute& R, bool square = false) {
    static_assert(OZ2_MAXS <= 32);
    if (!mo.ok || !mo.fold_first || mo.maxg < 2) return;
    const int d = R.digit_max;
    for (int i = 0; i < mo.s; ++i) {
        const int m = mo.m[i], q = mo.q[i];
        if (m < 5 || !(m & 1)) continue;
        if (square) {
            if (mo.mode[i] != OZ2_SPLIT_SQ || mo.maxg_m[i] < 2 || m != q * q) continue;
        } else if (mo.mode[i] != OZ2_SPLIT_WIDE && mo.mode[i] != OZ2_SPLIT_BAL)
            continue;
        const uint32_t digits = oz2_digit_planes(m, d, R.ndig);
        Oz2ProductGroup gr[OZ2_MAXPROD];
        const uint32_t np = oz2_product_groups(m, gr, d, R.ndig, mo.maxg_m[i]);
        if (square && (digits != 2 || np != 2)) continue;
        if (np != digits && np != 2 * digits - 1) continue;
        const gemm_args::Horner shape{digits, np};
        bool ok = true;
        int coeff = 1;
        for (uint32_t j = 0; j < np; ++j) {
            const auto& g = gr[j];
            double bound = oz2_group_bound(m, g, R.K, d, R.ndig, R.smax);
            if (square && j == 1) {
                if (mo.mid_fold[i]) bound = oz2_mid_fold_bound(m, R.K, d, R.ndig, R.smax);
            } else {
                bound += (m / 2 + 2) * q;
            }
            if ((uint32_t)g.a0 != shape.a0(j) || (uint32_t)g.b0 != shape.b0(j) || (uint32_t)g.g != shape.length(j) ||
                (coeff - int(g.coeff_lo)) % m || bound + m > (1 << 24) || (!square && j == 0 && bound >= (1 << 22))) {
                ok = false;
                break;
            }
            coeff = coeff * q % m;
        }
        if (ok) {
            mo.horner_mask |= 1u << i;
            mo.nout -= int(np) - 1;
        }
    }
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

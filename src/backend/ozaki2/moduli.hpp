// SPDX-License-Identifier: Apache-2.0
#pragma once
// Ozaki scheme II: selection of the moduli and of the integer width b (host side).
//
// From the inner dimension K and a limit on the number of moduli, choose pairwise coprime
// moduli m_i and the width b (bits kept of each scaled operand; default cap 54) that their
// CRT window covers. Two conditions must hold:
//   (i)  the raw sums are exact within the chosen accumulator, with bounds
//        |C_i| <= K*r_max^2 for INT8 and K*d^2 for individual digit products;
//   (ii) the product M of the moduli exceeds 2*max|C'| (the CRT window is wide enough).
// candidates.hpp selects the set, accumulation.hpp checks and groups its
// products, and crt.hpp computes the slicing and reconstruction constants.
#include <algorithm>
#include <cmath>
#include "ozaki2/candidates.hpp"
#include "ozaki2/accumulation.hpp"
#include "ozaki2/crt.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// Select the moduli and the width on the path of this format (OZ2_PARAM: the largest
// modulus mod_cap, the digit bound, the shape of the digits, the sparse digit bound and
// the row of the stage-time model; OZ2_ACC_BITS: the width within which |C_i| = K*rmax^2
// is read back exactly, INT8 only).
//   M, N        output dimensions; only the DRAM estimate of the stage-time model uses them
//   K           inner dimension
//   num_moduli  limit on the number of moduli (each modulus costs matrix products)
//   b_cap       cap on the width b (default 54; the automatic precision passes the value
//               it derived from the input). The structural cap is 100.
// With a model row (OZ2_PARAM.awe nonzero) the set is the one the model search finds for
// the window of b = b_cap (awe.hpp: a heuristic with cutoffs, so not necessarily the set
// that minimizes the model); if the search returns no set, the table selection is used.
// The CRT window is the worst case: |C'| <= K*2^(2b) for |a~|, |b~| <= 1, i.e. log2 K
// bits on top of 2b+1.
static inline Ozaki2Moduli ozaki2_choose_moduli(uint32_t M, uint32_t N, uint32_t K, int num_moduli, int b_cap) {
    const int digit_max = OZ2_PARAM.digit_bound;
    const Oz2Ndig ndig = OZ2_PARAM.nd();
    int mod_cap = OZ2_PARAM.mod_cap, smax = OZ2_PARAM.sparse_max;
    const double Wlog2 = std::log2((double)K);
    // Sparse digits (FP8, |digit| <= 32) are used only while the digit product K*smax^2
    // plus the modulus stays within the exact FP32 integers, 2^24 (K <= 16381 for
    // smax = 32). A larger K uses dense digits (|digit| <= digit_max) with the table
    // OZ2_TABLE_F8 and the modulus cap (2*digit_max+1)^2 = 1089.
    if (smax && digit_max && (double)K * smax * smax + mod_cap > std::ldexp(1.0, 24)) {
        smax = 0;
        mod_cap = std::min(mod_cap, (2 * digit_max + 1) * (2 * digit_max + 1));
    }
    Ozaki2Moduli o;
    const Oz2SelRoute R{K, mod_cap, OZ2_ACC_BITS, digit_max, smax, ndig};
    int m_cap = 0;
    const Oz2Table tb = oz2_candidate_table(R, m_cap);
    double logM = 0.0;
    const bool fixed_set = oz2_pick_candidates(o, logM, R, tb, m_cap, num_moduli, b_cap, Wlog2, OZ2_PARAM.awe, M, N);
    o.b = oz2_width_from_window(logM, Wlog2, b_cap);
    const int b = o.b;
    // No safety margin is added to the required amount: 2b+1+log2(K) is exactly what the
    // worst case |C'| <= K*2^2b needs, so the CRT result is unique once it is met. An
    // excess is not "safe" but a loss of accuracy: the reconstruction solves the fraction
    // C'/M to a fixed absolute accuracy, and a larger M makes the fraction smaller.
    // OZ2_WIN_EPS only expresses the strict inequality in the log2 comparison.
    const double need_log2 = 2.0 * b + 1.0 + Wlog2 + OZ2_WIN_EPS;
    // A set chosen by the model is neither trimmed nor reselected.
    if (!fixed_set) {
        oz2_trim_tail(o.m, logM, need_log2);
        oz2_reselect_tail(o.m, logM, need_log2, R, m_cap);
    }
    o.s = (int)o.m.size();
    // Even all candidates may fall short of need_log2 (paths with a small modulus cap, or
    // a large K). Going on would give a plausible but wrong result without any error, so
    // it is detected here. OZ2_MAXS is the array length of the kernels.
    o.ok = (logM >= need_log2) && o.s > 0 && o.s <= OZ2_MAXS && o.s <= num_moduli && b > 0;
    // The CRT needs pairwise coprime moduli (otherwise y_i does not exist). The table and
    // the reselection ensure it; a violation would silently give wrong results, so it is
    // checked exhaustively (s <= 24).
    for (int i = 0; i < o.s; ++i)
        for (int j = i + 1; j < o.s; ++j)
            if (std::gcd(o.m[i], o.m[j]) != 1) o.ok = false;
    // The accumulation conditions are evaluated even for an unusable set: the error
    // message reads them.
    oz2_check_accumulation(o, R);
    oz2_plan_concat(o, R);
    oz2_layout(o, R);
    if constexpr (OZ2_PARAM.awe == OZ2_AWE_BFP2 || OZ2_PARAM.awe == OZ2_AWE_BFP4 || OZ2_PARAM.awe == OZ2_AWE_BFP8)
        oz2_plan_horner(o, R, OZ2_PARAM.awe == OZ2_AWE_BFP8);
    oz2_crt_constants(o);
    return o;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

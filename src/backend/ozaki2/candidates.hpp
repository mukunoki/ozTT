// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <vector>
#include "ozaki2/moduli_types.hpp"
#include "ozaki2/awe.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// --- Candidate tables -----------------------------------------------------------------------
// INT8: pairwise coprime integers in descending order: 255, 254 = 2*127 and the entries of
// the GEMMul8 table down to 173, then the primes 167, 163, 157, 151, OZ2_MAXS = 24 entries
// in all (the last four serve inputs that need b above 80). 256 of the GEMMul8 table is
// not usable: residues are carried as sign-magnitude UInt8, and the symmetric
// representative -128 does not fit 7 bits; 2 and 127 occur in no other entry and
// log2(254) is practically 8. 169 = 13^2 is left out: it is not coprime to 247 = 13*19.
// When K is so large that K*floor(m/2)^2 <= 2^31-1 lowers the modulus cap below 255, the
// selection appends coprime integers below 151 in descending order (oz2_pick_candidates).
static constexpr int OZ2_TABLE_I8[] = {255, 254, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217,
                                       211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151};
static constexpr int OZ2_TABLE_I8_MIN = 151;  // smallest entry; the extension starts below it

// FP8 with dense digits: the FP8 table of GEMMul8 (descending, pairwise coprime, from
// 1089). The first six entries are squares (33^2, 32^2, 31^2, 29^2, 25^2, 23^2): there are
// two ways to carry a modulus with three products, one for squares and one for
// non-squares (split.hpp).
static constexpr int OZ2_TABLE_F8[] = {1089, 1024, 961, 841, 625, 529, 511, 509, 503, 499,
                                       491,  487,  481, 479, 467, 463, 461, 457, 449, 443};

// FP8 with sparse digits (sparse_max = 32): pairwise coprime squares q^2 in descending
// order; q > 33 must be odd (the digit set S_32 contains a complete residue system modulo
// q for q <= 33 and for odd q <= 49). 33^2, 45^2 and 35^2 are left out because they share
// a factor with 39^2, 25^2 or 49^2. The primes after the squares (Karatsuba) serve widths
// above the default.
static constexpr int OZ2_TABLE_F8S[] = {2401, 2209, 1849, 1681, 1521, 1369, 1024, 961, 841, 625, 529, 361,
                                        289,  121,  509,  503,  499,  491,  487,  479, 467, 463, 461, 457};

// Digit bound 32 (TF32; BF16, FP16 and BFP8 only when the stage-time model returns no
// set): squares q^2 with pairwise coprime q <= 64. A square needs 3 products and its digit
// bound is ceil(q/2) <= 32. The reselection of the last two moduli considers every usable
// integer up to the cap, so Karatsuba and WIDE moduli may still enter.
static constexpr int OZ2_TABLE_B8[] = {4096, 3969, 3721, 3481, 3025, 2809, 2209, 1849,
                                       1681, 1369, 961,  841,  529,  361,  289,  169};

// Digit bound 7 (BFP4, only when the stage-time model returns no set): squares q^2 with
// q <= 2d+1 first, then primes in descending order, carried with two balanced digits
// (4 products); radix-16 Karatsuba would need digits up to 15.
static constexpr int OZ2_TABLE_B4[] = {225, 196, 169, 121, 223, 211, 199, 197, 193, 191, 181,
                                       179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127};

// Digit bound 1 (BFP2, only when the stage-time model returns no set): moduli up to
// 3^5 = 243 carried with balanced ternary digits.
static constexpr int OZ2_TABLE_B2[] = {243, 242, 241, 239, 235, 233, 229, 227, 223, 221,
                                       217, 211, 199, 197, 193, 191, 181, 179, 173, 167};

// INT8: whether the GEMM output bound K*floor(m/2)^2 fits the magnitude of a sign-magnitude
// int32, 2^acc_bits - 1 (integer arithmetic; the residues are symmetric, |r| <= floor(m/2)).
static inline bool oz2_int8_fits(uint32_t K, int m, int acc_bits) {
    const unsigned __int128 r = (unsigned)(m / 2);
    return (unsigned __int128)K * r * r <= (((unsigned __int128)1 << acc_bits) - 1);
}

// Largest |r| with K*r^2 <= 2^acc_bits - 1.
static inline long oz2_int8_rmax(uint32_t K, int acc_bits) {
    const unsigned __int128 lim = ((unsigned __int128)1 << acc_bits) - 1;
    long r = (long)std::floor(std::sqrt((double)lim / (double)K));
    while (r > 0 && (unsigned __int128)K * r * r > lim) --r;
    while ((unsigned __int128)K * (r + 1) * (r + 1) <= lim) ++r;
    return r;
}

// Candidate table of the path and the cap m_cap on the moduli. With digit splitting the
// GEMMs see digits (|digit| <= digit_max), not residues, so the sums are bounded by
// K*digit_max^2 regardless of the modulus; the moduli need no cap below mod_cap, and
// oz2_check_accumulation checks the sums instead.
struct Oz2Table {
    const int* t;
    int n;
};
static inline Oz2Table oz2_candidate_table(const Oz2SelRoute& R, int& m_cap) {
    auto table = [](const auto& t) { return Oz2Table{t, (int)std::size(t)}; };
    m_cap = R.mod_cap;
    // balanced n digits (BFP2)
    if (R.ndig.n > 2) return table(OZ2_TABLE_B2);
    // sparse digits (FP8)
    if (R.smax) return table(OZ2_TABLE_F8S);
    // digit bound above 16
    if (R.digit_max > 16) return table(OZ2_TABLE_B8);
    // digit bound below 16 (BFP4)
    if (R.digit_max && R.digit_max < 16) return table(OZ2_TABLE_B4);
    if (R.digit_max) return table(OZ2_TABLE_F8);
    // INT8 multiplies the residues themselves, so only moduli whose |C_i| = K*rmax^2 is
    // read back exactly are usable. The limit is 2^acc_bits - 1, not 2^acc_bits: the
    // magnitude of a sign-magnitude int32 has 31 bits. rmax is computed in integers.
    m_cap = (int)std::min<long>(R.mod_cap, 2 * oz2_int8_rmax(R.K, R.acc_bits) + 1);
    return table(OZ2_TABLE_I8);
}

// Put the initial candidates into o.m and return log2 of their product in logM. A set
// chosen by the stage-time model (awe) is used as it is, without dropping or reselecting
// the tail (return value true). Otherwise the first num_moduli usable entries of the table
// are taken, plus the extension of the INT8 table.
static inline bool oz2_pick_candidates(Ozaki2Moduli& o, double& logM, const Oz2SelRoute& R, Oz2Table tb, int m_cap,
                                       int num_moduli, int b_cap, double Wlog2, int awe, uint32_t Mdim, uint32_t Ndim) {
    bool fixed_set = false;
    logM = 0.0;
    if (awe && R.digit_max) {
        const double need_awe = 2.0 * std::min(b_cap, OZ2_MAXDIGIT * OZ2_DIGIT_BITS) + 1.0 + Wlog2 + OZ2_WIN_EPS;
        const std::vector<int> ms = oz2_awe_choose(R.K, awe, m_cap, R.digit_max, R.ndig, R.smax, need_awe,
                                                   OZ2_TAIL_EXCESS_TOL, std::min(num_moduli, OZ2_MAXS), Mdim, Ndim);
        if (!ms.empty()) {
            for (int mm : ms) {
                o.m.push_back(mm);
                logM += std::log2((double)mm);
            }
            fixed_set = true;
        }
    }
    if (!fixed_set)
        for (int t = 0; t < tb.n; ++t) {
            int mm = tb.t[t];
            if ((int)o.m.size() >= num_moduli) break;
            if (mm > m_cap || !R.usable(mm)) continue;
            o.m.push_back(mm);
            logM += std::log2((double)mm);
        }
    // Extension of the INT8 table: when K is large and the table entries up to m_cap are
    // fewer than requested, append integers below 151 in descending order that are coprime
    // to everything taken so far. If the window is then exceeded, oz2_trim_tail drops
    // moduli from the end (the extension side).
    if (!fixed_set && !R.digit_max) {
        const int want = std::min(num_moduli, OZ2_MAXS);
        for (int mm = std::min(m_cap, OZ2_TABLE_I8_MIN - 1); mm >= 3 && (int)o.m.size() < want; --mm) {
            bool cop = true;
            for (int x : o.m)
                if (std::gcd(x, mm) != 1) {
                    cop = false;
                    break;
                }
            if (!cop) continue;
            o.m.push_back(mm);
            logM += std::log2((double)mm);
        }
    }
    o.m_cap = m_cap;
    o.ncand = (int)o.m.size();
    o.model_set = fixed_set;
    o.s = (int)o.m.size();
    return fixed_set;
}

// Width b from the CRT window. The scaled operands satisfy |a~|, |b~| <= 1, so
//     |C'| <= K * 2^(2b) < M/2
// is sufficient; hence b = floor((log2 M - 1 - log2 K)/2), and the fraction C'/M then uses
// almost the whole range up to 1/2. Leaving window unused and overflowing the window both
// lose accuracy. The window condition is strict (OZ2_WIN_EPS), so the bound on b is taken
// stricter by EPS as well; with exact equality b drops by one instead of failing.
// Two caps apply: OZ2_MAXDIGIT*OZ2_DIGIT_BITS = 100, the width that A' with 5 radix-2^20
// digits can carry, and the caller's b_cap (default 54). 54 is a design decision
// ("FP64-equivalent"), not lossless: for inputs whose exponents spread within a row the
// captured information keeps growing with b, which is what the automatic precision
// (auto_precision.hpp) exploits by passing a larger b_cap.
static inline int oz2_width_from_window(double logM, double Wlog2, int b_cap) {
    const double room = logM - 1.0 - Wlog2 - OZ2_WIN_EPS;
    const int b_win = (int)std::floor(room / 2.0);
    return std::min(std::min(b_win, OZ2_MAXDIGIT * OZ2_DIGIT_BITS), b_cap);
}

// When b is capped, the product of the requested number of moduli exceeds the window. The
// surplus does not add accuracy (it only makes the fraction C'/M smaller), so moduli are
// dropped from the end while the window stays covered; each modulus costs matrix products.
static inline void oz2_trim_tail(std::vector<int>& m, double& logM, double need_log2) {
    while (m.size() > 2) {
        double l2 = std::log2((double)m.back());
        if (logM - l2 < need_log2) break;
        m.pop_back();
        logM -= l2;
    }
}

// Reselect the last two moduli: replace them by one modulus or a coprime pair that covers
// the window with as little excess as possible. The table has steps of several bits per
// modulus, and the excess would be lost from the accuracy of the fraction, because the
// reconstruction solves C'/M to a fixed absolute accuracy.
// Order of preference (lexicographic, see `better`): fewer matrix products in the tail;
// excess within OZ2_TAIL_EXCESS_TOL; fewer GEMM outputs and digit planes; smaller excess.
// The product count comes first because with digit splitting a modulus costs 3 or 4
// products, and minimizing the excess alone can pick 4-product moduli. For INT8 every
// modulus is one product, so a single modulus that suffices wins.
static inline void oz2_reselect_tail(std::vector<int>& m, double& logM, double need_log2, const Oz2SelRoute& R,
                                     int m_cap) {
    if (!(m.size() >= 2 && logM > need_log2)) return;
    const uint32_t K = R.K;
    const int digit_max = R.digit_max, smax = R.smax;
    const Oz2Ndig ndig = R.ndig;
    std::vector<int> head(m.begin(), m.end() - 2);
    double base = 0.0;
    for (int x : head) base += std::log2((double)x);
    auto cop_head = [&](int mm) {
        for (int x : head)
            if (std::gcd(mm, x) != 1) return false;
        return true;
    };
    double best = logM;
    int bp = m[m.size() - 2], bq = m.back();
    // Candidates with equal product counts and an excess within the tolerance are compared
    // by the number of GEMM outputs after concatenation (oz2_nout), then by digit planes:
    // fewer outputs mean fewer GEMM launches and composition inputs, fewer planes less
    // slice output. The excess is a loss of accuracy, hence the tolerance. The
    // concatenation bound is estimated with the modulus cap m_cap (the bound of the final
    // set, which uses its largest modulus, is at least this).
    auto maxg_est_of = [&](int mm) { return digit_max ? oz2_maxg_for(mm, K, m_cap, digit_max, ndig, smax) : 1; };
    auto layout_cost_raw = [&](int mm) {
        if (!digit_max) return 0;
        return 1000 * (int)oz2_nout(mm, digit_max, ndig, maxg_est_of(mm)) + oz2_digit_planes(mm, digit_max, ndig);
    };
    // The per-candidate values are looked up many times in the pair loop; tabulate them
    // for the usable moduli in 3..m_cap. Every modulus looked up is one of those: the
    // current tail comes from the candidate table (usable entries up to m_cap, and for
    // INT8 the extension down to 3), and the loops below test usable_c first.
    std::vector<char> use_c(m_cap + 1, 0);
    std::vector<int> np_c(m_cap + 1, 0), lay_c(m_cap + 1, 0);
    for (int mm = 3; mm <= m_cap; ++mm)
        if (R.usable(mm)) {
            use_c[mm] = 1;
            np_c[mm] = R.nprod(mm);
            lay_c[mm] = layout_cost_raw(mm);
        }
    auto layout_cost = [&](int mm) { return lay_c[mm]; };
    auto usable_c = [&](int mm) { return mm >= 3 && mm <= m_cap && use_c[mm]; };
    auto nprod_c = [&](int mm) { return np_c[mm]; };
    auto over_tol = [&](double l) { return (l - need_log2) > OZ2_TAIL_EXCESS_TOL ? 1 : 0; };
    int bcost = nprod_c(bp) + nprod_c(bq);         // matrix products of the current tail
    int blay = layout_cost(bp) + layout_cost(bq);  // outputs and digit planes of the current tail
    // Replace when (products, excess over tolerance, outputs and planes, logM) is smaller.
    auto better = [&](int c, int lay, double l) {
        if (c != bcost) return c < bcost;
        if (over_tol(l) != over_tol(best)) return over_tol(l) < over_tol(best);
        return lay < blay || (lay == blay && l < best);
    };
    // If the kept head contains an even modulus, only odd candidates can be coprime to it,
    // so the search steps by 2. With an all-odd (short) head even candidates are tried too.
    // The search starts at 3 because small moduli have fine steps in log2 and approach the
    // required amount closely.
    bool head_even = false;
    for (int x : head) head_even = head_even || (x % 2 == 0);
    const int pstep = head_even ? 2 : 1;
    for (int p2 = 3; p2 <= m_cap; p2 += pstep) {
        if (!usable_c(p2) || !cop_head(p2)) continue;
        double lp = base + std::log2((double)p2);
        if (lp >= need_log2 && better(nprod_c(p2), layout_cost(p2), lp)) {
            best = lp;
            bp = p2;
            bq = 0;
            bcost = nprod_c(p2);
            blay = layout_cost(p2);
        }
        // (p, q) and (q, p) are the same pair, so q runs above p2 only.
        for (int q = p2 + pstep; q <= m_cap; q += pstep) {
            if (!usable_c(q) || std::gcd(p2, q) != 1 || !cop_head(q)) continue;
            double lq = lp + std::log2((double)q);
            const int c = nprod_c(p2) + nprod_c(q), lay = layout_cost(p2) + layout_cost(q);
            if (lq >= need_log2 && better(c, lay, lq)) {
                best = lq;
                bp = p2;
                bq = q;
                bcost = c;
                blay = lay;
            }
        }
    }
    m = head;
    m.push_back(bp);
    if (bq) m.push_back(bq);
    logM = best;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

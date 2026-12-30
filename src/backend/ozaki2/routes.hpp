// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "common/format.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// --- Paths: how each format takes its moduli ---------------------------------------

// Shape of the digits of a residue (Oz2Route::nd()); the per-modulus functions take it.
//   n    number of digits (2 or 5); also the compile-time argument NRDIG of the slicer.
//   one  carry a small modulus whose residues all fit one digit (|r| <= d; m <= 65 for
//        d = 32) as a single digit plane (OZ2_SPLIT_ONE). Such moduli sit next to moduli
//        whose digit bound is larger, so the concatenation bound and the accumulation
//        conditions are evaluated per digit plane (oz2_plane_bound) instead of with the
//        path-wide digit bound.
struct Oz2Ndig {
    int n = 2;
    bool one = false;
    constexpr Oz2Ndig(int n_ = 2, bool one_ = false) : n(n_), one(one_) {}
};
// The scheme II path of one format.
struct Oz2Route {
    int mod_cap;             // largest modulus
    int digit_bound;         // bound d on |digit| actually used (0: no digit splitting, the INT8 path)
    int nrdig;               // digits of a residue: 2, or 5 (balanced ternary of BFP2; per modulus the
                             // smallest count up to 5)
    uint32_t def_s;          // limit on the number of moduli when the evaluator fixes the width b and
                             // the caller gives no max_moduli (choose_moduli_and_width in plan.hpp)
    int sparse_max = 0;      // bound of the sparse digits (0: unused). Up to digit_bound every integer
                             // may be a digit; beyond it, up to sparse_max, only the integers the format
                             // represents exactly (FP8/e4m3: the even integers in 16..32). FP8 only.
    int awe = 0;             // 0: take the moduli from the table and reselect the last two;
                             // otherwise the row (OZ2_AWE_*) of the stage-time model that selects the set
    bool one_digit = false;  // mix in one-digit moduli (Oz2Ndig::one)
    constexpr Oz2Ndig nd() const { return Oz2Ndig(nrdig, one_digit); }
};

// Row numbers of the stage-time model (rows of OZ2_AWE_COEF in awe.hpp, 1-based). New
// numbers go before OZ2_AWE_END: the coefficient table is declared with OZ2_AWE_COUNT rows.
enum {
    OZ2_AWE_NONE = 0,
    OZ2_AWE_BFP4 = 1,
    OZ2_AWE_BFP2 = 2,
    OZ2_AWE_BF16 = 3,
    OZ2_AWE_FP16 = 4,
    OZ2_AWE_BFP8 = 5,
    OZ2_AWE_END
};
inline constexpr int OZ2_AWE_COUNT = OZ2_AWE_END - 1;
// INT8: residues are carried as they are (sign-magnitude UInt8), so the moduli are at most 255.
inline constexpr Oz2Route OZ2_ROUTE_INT8 = {255, 0, 2, 16u};

// FP8 (e4m3): digits in S_32 = {0..16} and the even integers {18..32} (and negatives) reach
// moduli up to 49^2 = 2401. With digits limited to [-16,16] the cap is 33^2 = 1089; a large
// K that cannot use the sparse digits falls back to that (ozaki2_choose_moduli).
inline constexpr Oz2Route OZ2_ROUTE_FP8 = {2401, 16, 2, 14u, 32};

// Digit bound 32 with the table selection (TF32).
inline constexpr Oz2Route OZ2_ROUTE_D32 = {4096, 32, 2, 11u};

// Digit bound 32 with the stage-time model (BF16, FP16, BFP8): squares, Karatsuba and wide
// moduli mixed with one-digit moduli (m <= 65); the concatenation bound is per modulus.
inline constexpr Oz2Route OZ2_ROUTE_BF16A = {4096, 32, 2, 24u, 0, OZ2_AWE_BF16, true};
inline constexpr Oz2Route OZ2_ROUTE_FP16A = {4096, 32, 2, 24u, 0, OZ2_AWE_FP16, true};
inline constexpr Oz2Route OZ2_ROUTE_BFP8A = {4096, 32, 2, 24u, 0, OZ2_AWE_BFP8, true};

// BFP4: squares (up to 225), radix-8 Karatsuba (up to 113), two balanced digits (up to 225)
// and three balanced digits (up to 15^3 = 3375), chosen per modulus; the set is selected
// with the stage-time model.
inline constexpr Oz2Route OZ2_ROUTE_BFP4 = {3375, 7, 2, 24u, 0, OZ2_AWE_BFP4};

// BFP2: balanced ternary with n digits (n = 1..5, moduli up to 3^n), the smallest n per
// modulus; the set is selected with the stage-time model.
inline constexpr Oz2Route OZ2_ROUTE_BFP2 = {243, 1, 5, 24u, 0, OZ2_AWE_BFP2};

// Format -> path. The digit bound is not the exact integer range of the format alone: the
// accumulator limits it as well (one GEMM adds K digit products, which must stay exact).
struct Oz2RouteRow {
    OzFmt fmt;
    Oz2Route r;
};
inline constexpr Oz2RouteRow OZ2_ROUTES[] = {
    // No digit splitting. With 8-bit moduli the same window needs 16 moduli.
    {OzFmt::INT8, OZ2_ROUTE_INT8},
    // Dense digits are bounded by the format (16); the sparse digit set of e4m3 reaches the
    // squares of odd q <= 49 (method (E) below). When K*32^2 plus the modulus exceeds 2^24
    // (K > 16381) the path returns to dense digits and moduli up to 1089.
    {OzFmt::FP8, OZ2_ROUTE_FP8},
    // Stored as FP32 and multiplied as TF32. Same digit bound 32 as BF16, but the moduli
    // come from the table (no one-digit moduli, no stage-time model). 4 bytes per element,
    // so large problems are processed in output row bands (plan_bands in plan.hpp).
    {OzFmt::FP32, OZ2_ROUTE_D32},
    // BF16 represents integers up to 256 exactly, so the accumulator sets the digit bound
    // (d <= 32 for K = 14080), as for BFP8; only the carried format differs.
    {OzFmt::BF16, OZ2_ROUTE_BF16A},
    // BFP8 represents +-127 exactly; the accumulator sets the digit bound: one GEMM adds K
    // digit products, so 2*log2(d) + ceil(log2 K) <= 24, i.e. d <= 32 for K = 14080. With
    // d = 32 two balanced digits reach moduli up to 4 d^2 = 4096. The composition reduces
    // the digit products modulo m first (fold_first, oz2_plan_concat in accumulation.hpp).
    {OzFmt::BFP8, OZ2_ROUTE_BFP8A},
    // BFP4 represents integers up to 7 exactly, so here the format sets the digit bound;
    // the methods per modulus are (A), (B) with radix 8, (C) and (D) with three digits
    // (OZ2_ROUTE_BFP4 above).
    {OzFmt::BFP4, OZ2_ROUTE_BFP4},
    // BFP2 represents only +-1, so two digits reach (2d+1)^2 = 9 and the window is out of
    // reach; every modulus is carried with balanced ternary digits, method (D)
    // (OZ2_ROUTE_BFP2 above).
    {OzFmt::BFP2, OZ2_ROUTE_BFP2},
    // The splitting rules and the digit bound of BF16; the set is selected with its own
    // row of the stage-time model, so it can differ from the BF16 set. The digits are
    // written as binary16 bit patterns.
    {OzFmt::FP16, OZ2_ROUTE_FP16A},
};

// Path of a format (an all-zero path for a format missing from the table; excluded below).
constexpr Oz2Route oz2_param(OzFmt f) {
    for (const Oz2RouteRow& x : OZ2_ROUTES)
        if (x.fmt == f) return x.r;
    return {};
}

// Every format appears exactly once.
constexpr bool oz2_routes_cover() {
    for (OzFmt f : OZ_FMTS) {
        int n = 0;
        for (const Oz2RouteRow& x : OZ2_ROUTES) n += (x.fmt == f);
        if (n != 1) return false;
    }
    return sizeof(OZ2_ROUTES) / sizeof(OZ2_ROUTES[0]) == sizeof(OZ_FMTS) / sizeof(OZ_FMTS[0]);
}
static_assert(oz2_routes_cover(), "a format is missing from OZ2_ROUTES or appears twice");

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

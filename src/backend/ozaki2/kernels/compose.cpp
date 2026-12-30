// SPDX-License-Identifier: Apache-2.0
// compose.cpp
#include "../../common/kernels/sfpu_tf.h"
#include "../../common/kernels/sfpu_lreg.h"
#include "residue16.h"
#include "digit_proc.h"
#include "args.h"     // argument layouts and CB numbers (the limit OZ2_MAXPROD is in digit_limits.h)

constexpr auto cb_p   = tt::CBIndex(oz2_args::CB_PLANE_IN);    // input (pushed by plane_reader.cpp)
constexpr auto cb_out = tt::CBIndex(oz2_args::CB_PLANE_OUT);   // output (written by modslice_writer.cpp)
// Radix of the 2^12 split and its reciprocal (both are powers of 2, so they are exact in float)
constexpr float SPLIT     = (float)(1u << OZ2_COMPOSE_SPLIT_BITS);
constexpr float SPLIT_INV = 1.0f / SPLIT;

#ifndef OZ_LREG
#define OZ_LREG 0
#endif
constexpr uint32_t GRP = 7, SUM = 7;
#ifdef TRISC_MATH

template <uint32_t N, bool FOLD>
inline void lreg_compose_n(bool first, bool last, float m, float rinv, const float* a, const float* b) {
    LREG_RUN([&] {
        lreg_const1(rinv); lreg_const2(m);
        lreg_rows([&](LregDev& w) {
            if (!first) w.ld(6, SUM);
#pragma GCC unroll 8
            for (uint32_t j = 0; j < N; j++) {
                w.ld(0, j);
                if constexpr (FOLD) oz2_proc::compose_fold(w, first && j == 0, LREG_C2, LREG_C1, b[j]);
                else                oz2_proc::compose_split(w, first && j == 0, a[j], b[j], SPLIT, SPLIT_INV);
            }
            if (last) {
                sfpu_proc::ModRound(w, 6, 6, 4, LREG_C2, LREG_C1);
            }
#ifdef OZ2_RES16
            if (last) oz2_res16::store(w, 6, SUM);
            else
#endif
                w.st(6, SUM);
        });
    });
}
template <bool FOLD>
inline void lreg_compose(uint32_t n, bool first, bool last, float m, float rinv, const float* a, const float* b) {

    auto run = [&](auto N) {
        if (first) { if (last) lreg_compose_n<N(), FOLD>(true, true, m, rinv, a, b);
                     else      lreg_compose_n<N(), FOLD>(true, false, m, rinv, a, b); }
        else       { if (last) lreg_compose_n<N(), FOLD>(false, true, m, rinv, a, b);
                     else      lreg_compose_n<N(), FOLD>(false, false, m, rinv, a, b); }
    };
    switch (n) {
        case 1: run(std::integral_constant<uint32_t, 1>{}); break;
        case 2: run(std::integral_constant<uint32_t, 2>{}); break;
        case 3: run(std::integral_constant<uint32_t, 3>{}); break;
        case 4: run(std::integral_constant<uint32_t, 4>{}); break;
        case 5: run(std::integral_constant<uint32_t, 5>{}); break;
        case 6: run(std::integral_constant<uint32_t, 6>{}); break;
        default: run(std::integral_constant<uint32_t, 7>{}); break;
    }
}
#endif

void kernel_main() {
    using namespace oz2_args;
    const uint32_t ntiles = get_arg_val<uint32_t>(CP_NTILES);
    const uint32_t np     = get_arg_val<uint32_t>(CP_NP);
    const float m    = fbf(get_arg_val<uint32_t>(CP_MOD));
    const float rinv = fbf(get_arg_val<uint32_t>(CP_RINV));
    // Composition method. 1 reduces the digit products modulo m first (see the loop below and the
    // header comment). B[] then holds the raw coefficients.
    const uint32_t fold_first = get_arg_val<uint32_t>(CP_FOLD_FIRST);
    constexpr uint32_t MAXPROD = OZ2_MAXPROD;   // limit shared with the host (digit_limits.h)
    float B[MAXPROD], A[MAXPROD];
    // The coefficients are passed in MAXPROD slots (the number of runtime arguments is the same for
    // every modulus. The layout is cp_coeff_* in args.h)
    for (uint32_t j = 0; j < np; j++) { B[j] = fbf(get_arg_val<uint32_t>(cp_coeff_lo(j)));
                                        A[j] = fbf(get_arg_val<uint32_t>(cp_coeff_hi(j))); }

#if OZ_LREG
    init_sfpu(cb_p, cb_out);
    copy_tile_to_dst_init_short(cb_p);
    pack_reconfig_data_format(cb_out);
    for (uint32_t ti = 0; ti < ntiles; ti++) {
        cb_wait_front(cb_p, np);
        tile_regs_acquire();
        for (uint32_t j0 = 0; j0 < np; j0 += GRP) {
            const uint32_t n = (np - j0 < GRP) ? np - j0 : GRP;
            copy_tile_to_dst_init_short(cb_p);
            for (uint32_t j = 0; j < n; j++) copy_tile(cb_p, j0 + j, j);
            if (fold_first) MATH((lreg_compose<true>(n, j0 == 0, j0 + n == np, m, rinv, A + j0, B + j0)));
            else            MATH((lreg_compose<false>(n, j0 == 0, j0 + n == np, m, rinv, A + j0, B + j0)));
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(SUM, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
        cb_pop_front(cb_p, np);
    }
    return;
#endif
    SfpuDev w;

    for (uint32_t ti = 0; ti < ntiles; ti++) {
        cb_wait_front(cb_p, np);
        tile_regs_acquire();
        init_sfpu(cb_p, cb_out);
        copy_tile_to_dst_init_short(cb_p);
        // Load the digit products one at a time into reg0 and add them into the total sum reg6 (the
        // conditions of the two methods are explained in the header comment).
        for (uint32_t j = 0; j < np; j++) {
            copy_tile(cb_p, j, 0);
            if (fold_first) {
                oz2_proc::compose_fold(w, j == 0, m, rinv, B[j]);
            } else {
                oz2_proc::compose_split(w, j == 0, A[j], B[j], SPLIT, SPLIT_INV);
            }
        }
        ModRound(6, 4, m, rinv);   // reduce the total sum modulo m (symmetric residue)
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_reconfig_data_format(cb_out);
        pack_tile(6, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
        cb_pop_front(cb_p, np);
    }
}

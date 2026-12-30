// SPDX-License-Identifier: Apache-2.0
// Evaluate the weighted sum of partial products in the local registers.
#pragma once

#include <type_traits>
#include <utility>
#include "../../common/kernels/sfpu_lreg.h"
#include "recon_pack.h"

constexpr uint32_t HORNER_GRP = 5;
constexpr uint32_t HORNER_IN  = 3;

#ifdef TRISC_MATH

template <uint32_t N, bool FIRST, uint32_t NS, uint32_t RDX, class In>
__attribute__((noinline)) void lreg_horner() {
    LREG_RUN([&] {
        lreg_radix_const<RDX>();
        lreg_rows([&](LregDev& w) {
            using namespace dst;
            if constexpr (!FIRST) { w.ld(acc_hi, 0); w.ld(acc_mid, 1); w.ld(acc_lo, 2); }
#pragma GCC unroll 8
            for (uint32_t j = 0; j < N; j++) {
                const bool init = FIRST && j == 0;
                if (!init) lreg_mul_radix<RDX>(w);
                const int t = (int)((HORNER_IN + j) * 32);
                if (j < NS) {
                    if (init) { w.r[acc_hi] = In::value(t).get(); w.Set(acc_mid, 0.f); w.Set(acc_lo, 0.f); }
                    else      { w.r[term] = In::value(t).get(); sfpu_proc::tfAddS<3>(w); }
                } else {
                    if (init) { w.Set(acc_hi, 0.f); w.Set(acc_mid, 0.f); w.Set(acc_lo, 0.f); }
                    w.r[term] = In::hi(t).get(); sfpu_proc::tfAddS<3>(w);
                    w.r[term] = In::lo(t).get(); sfpu_proc::tfAddS<3>(w);
                }
            }
            w.st(acc_hi, 0); w.st(acc_mid, 1); w.st(acc_lo, 2);
        });
    });
}
#endif

constexpr uint32_t horner_nsingle(uint32_t d0, uint32_t n, uint32_t nsingle) {
    const uint32_t s = nsingle > d0 ? nsingle - d0 : 0u;
    return s < n ? s : n;
}

template <uint32_t G, uint32_t NDIAG, uint32_t NSINGLE, uint32_t RDX, class In>
ALWI void horner_group(tt::CBIndex cb_in) {
    constexpr uint32_t d0 = G * HORNER_GRP, n = NDIAG - d0 < HORNER_GRP ? NDIAG - d0 : HORNER_GRP;
    copy_tile_to_dst_init_short(cb_in);
    for (uint32_t j = 0; j < n; j++) copy_tile(cb_in, d0 + j, HORNER_IN + j);
    MATH((lreg_horner<n, G == 0, horner_nsingle(d0, n, NSINGLE), RDX, In>()));
}
template <uint32_t NDIAG, uint32_t NSINGLE, uint32_t RDX, class In, uint32_t... G>
ALWI void horner_groups(tt::CBIndex cb_in, std::integer_sequence<uint32_t, G...>) {
    (horner_group<G, NDIAG, NSINGLE, RDX, In>(cb_in), ...);
}

template <uint32_t NDIAG, uint32_t NSINGLE, uint32_t RDX, class In>
ALWI void horner_all(tt::CBIndex cb_in) {
    horner_groups<NDIAG, NSINGLE, RDX, In>(cb_in, std::make_integer_sequence<uint32_t, (NDIAG + HORNER_GRP - 1) / HORNER_GRP>{});
}

// SPDX-License-Identifier: Apache-2.0
// Split a scaled FP64 input into digit planes without materializing intermediate tiles.
#pragma once

#include "digits.h"
#include "digit_proc.h"
#include "../../common/kernels/slice_lreg.h"

constexpr uint32_t OZ2_FREE = 8 - OZ2_NDIGIT;
ALWI constexpr uint32_t oz2_plane_tile(uint32_t n) { return (OZ2_NDIGIT + n) & 7u; }

#ifdef TRISC_MATH

ALWI void lreg_make_digits() {
    LREG_RUN([&] {
        lreg_rows([&](LregDev& w) {
            using namespace dst;
            lreg_split_f64(w);
#pragma GCC unroll 8
            for (uint32_t i = 0; i < OZ2_NDIGIT; i++) {
                if (i) sfpu_proc::tfMulP2(w, OZ2_RDX_B);
                w.Cpy(acc_hi, keep); w.Rnd(keep); w.Sub(acc_hi, keep, acc_hi);
                w.st(keep, OZ2_NDIGIT - 1 - i);
            }
        });
    });
}

template <class F>
ALWI void lreg_modulus(float m, float rinv, const float* c, F&& body) {
    LREG_RUN([&] {
        lreg_const1(rinv); lreg_const2(m);
        lreg_rows([&](LregDev& w) {
            oz2_proc::residue<OZ2_NDIGIT>(w, LREG_C2, LREG_C1, c, [&](uint32_t r, uint32_t j) { w.ld(r, j); });
            body(w);
        });
    });
}
#endif

inline uint32_t oz2_slice_batches(uint32_t s, const uint32_t* np, uint32_t* first) {
    uint32_t nb = 0, i = 0;
    while (i < s) {
        first[nb] = i;
        uint32_t off = 0, n = i;
        while (n < s && off < OZ2_FREE) {
            const uint32_t end = off + np[n];
            if (end > 8 || (nb == 0 && end > OZ2_FREE && !(i == 0 && n + 1 == s))) break;
            off = end; n++;
        }
        i = n; nb++;
    }
    first[nb] = s;
    return nb;
}

template <class F>
ALWI void oz2_slice_lreg(uint32_t ntiles, uint32_t s, const uint32_t* np, tt::CBIndex cb_out, F&& slice) {
    uint32_t first[OZ2_MAXS + 2];
    const uint32_t nb = oz2_slice_batches(s, np, first);
    init_sfpu(cb_raw_w1, cb_out);
    for (uint32_t ti = 0; ti < ntiles; ti++) {
        raw_wait_input();
        for (uint32_t b = 0; b < nb; b++) {
            tile_regs_acquire();
            if (b == 0) { raw_copy_input(); MATH((lreg_make_digits())); }
            else        oz2_digits_copy(0, 1, 2, 3, 4);
            uint32_t off = 0;
            for (uint32_t i = first[b]; i < first[b + 1]; i++) { slice(i, off); off += np[i]; }
            tile_regs_commit();
            tile_regs_wait();
            if (b == 0 && nb > 1) {
                pack_reconfig_data_format(cb_dhi);
                for (uint32_t j = OZ2_NDIGIT; j-- > 0;) {
                    const auto cb_d = j ? cb_dhi : cb_dlo;
                    cb_reserve_back(cb_d, 1); pack_tile(j, cb_d); cb_push_back(cb_d, 1);
                }
            }
            pack_reconfig_data_format(cb_out);
            for (uint32_t n = 0; n < off; n++) {
                cb_reserve_back(cb_out, 1); pack_tile(oz2_plane_tile(n), cb_out); cb_push_back(cb_out, 1);
            }
            tile_regs_release();
            if (b == 0) {
                raw_pop_input();
                if (nb > 1) { cb_wait_front(cb_dhi, OZ2_NDIGIT - 1); cb_wait_front(cb_dlo, 1); }
            }
        }
        if (nb > 1) oz2_digits_pop();
    }
}

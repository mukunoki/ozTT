// SPDX-License-Identifier: Apache-2.0
// Digit decomposition primitives for scheme II.
#pragma once

#include <cstdint>
#include "../../common/kernels/sfpu_tf_proc.h"

namespace oz2_proc {

template <uint32_t ND, class W, class M, class R, class L>
ALWI void residue(W& w, const M& m, const R& rinv, const float* c, L&& ld) {
    using sfpu_proc::ModRound; using sfpu_proc::AddMul;
    ld(2, 0); ld(7, 1); ModRound(w, 7, 7, 4, m, rinv); AddMul(w, 2, 7, c[0], 2);
    ld(1, 2); ModRound(w, 1, 1, 4, m, rinv); AddMul(w, 2, 1, c[1], 2);
    if constexpr (ND >= 4) {
        ModRound(w, 2, 2, 4, m, rinv);
        if constexpr (ND >= 5) {
            ld(3, 4); ModRound(w, 3, 3, 4, m, rinv); AddMul(w, 2, 3, c[3], 2);
            ModRound(w, 2, 2, 4, m, rinv);
        }
        ld(0, 3); ModRound(w, 0, 0, 4, m, rinv); AddMul(w, 2, 0, c[2], 2);
    }
    ModRound(w, 2, 2, 4, m, rinv);
}

template <class W>
ALWI void split_bal_step(W& w, uint32_t x, float q, float qinv) {
    w.Cpy(2, 6); w.MulS(6, qinv); w.Rnd(6);
    w.Cpy(6, 7); sfpu_proc::SubMul(w, 2, 7, q, x);
    w.Cpy(6, 2);
}

template <class W>
ALWI void split_round(W& w, float q, float qinv) {
    w.Cpy(2, 6); w.MulS(6, qinv); w.Rnd(6);
    w.Cpy(6, 4); sfpu_proc::SubMul(w, 2, 4, q, 5);
}

template <class W>
ALWI void split_kar(W& w, float q, float qinv) {
    w.Cpy(2, 4); w.Ltz(4); w.MulS(4, -2.f); w.AddS(4, 1.f);
    w.MulS(4, q * 0.5f - 0.5f);
    w.Add(2, 4, 6); w.MulS(6, qinv); w.Rnd(6);
    w.Cpy(6, 4); sfpu_proc::SubMul(w, 2, 4, q, 5);
    w.Add(6, 5, 7);
}

template <class W, class M, class R>
ALWI void compose_fold(W& w, bool first, const M& m, const R& rinv, float b) {
    sfpu_proc::ModRound(w, 0, 0, 4, m, rinv);
    if (first) { w.MulS(0, b); w.Cpy(0, 6); }
    else       sfpu_proc::AddMul(w, 6, 0, b, 6);
}

template <class W>
ALWI void compose_split(W& w, bool first, float a, float b, float split, float split_inv) {
    w.Cpy(0, 4); w.MulS(4, split_inv); w.Rnd(4);
    w.Cpy(4, 5); sfpu_proc::SubMul(w, 0, 5, split, 5);
    w.MulS(4, a); sfpu_proc::AddMul(w, 4, 5, b, 4);
    if (first) w.Cpy(4, 6); else w.Add(6, 4, 6);
}

}

// SPDX-License-Identifier: Apache-2.0
//
// Ozaki scheme II: per-modulus procedures of the reconstruction (recon_crt.cpp), independent of the
// device API
// ---------------------------------------------------------------------------
// kernel_main of recon_crt.cpp runs, for every modulus, "read r_i into tmp0 -> k_i =
// ModRound(r_i*y_i) into keep -> multiply k_i by the fragments of 1/m_i and add them into the
// triple-float -> drop the integer part". The three steps after the read are placed here. As in
// sfpu_tf_proc.h, the type W of the tile-operation wrapper is a template parameter, so that the same
// procedures can be instantiated with other hooks: the kernel instantiates them with the device
// wrapper SfpuDev; the checks described in docs/sfpu_lemmas.md instantiated them with a host-side
// model of the SFPU operations, which is not part of this distribution.
// The read (copy_tile for the residue input, the sign-magnitude decoding of the INT8 path) uses CBs
// and the type-conversion tile operations and therefore stays in the kernel. How the constants
// (RAWMASK, NSMALL_FRAG, the number of limbs) are decided is defined in one place on the host side,
// oz2_recon_ct in ozaki2/moduli.hpp.
#pragma once
#include <cstdint>
#include "../../common/kernels/sfpu_tf_proc.h"

namespace crt_proc {

template <class W, class M, class R>
ALWI void term_k(W& w, bool raw, const M& m, const R& rinv, const float& yi) {
    using namespace dst;
    if (raw) sfpu_proc::ModRound(w, tmp0, tmp0, tmp1, m, rinv);
    w.MulS(tmp0, yi);          // r_i * y_i (|r_i*y_i| < m^2/2 for |r_i| <= m/2; below 2^12 if raw)
    sfpu_proc::ModRound(w, tmp0, keep, tmp1, m, rinv);
}

// Multiplies k_i in keep by the fragment c.frag(t,i) of 1/m_i. The product with the last fragment
// of rp0/rp2 is allowed to round; the products with the other fragments are exact. The rounding of
// the lowest word remains in the multi-word accumulation as a whole. The products are added one at a
// time into the triple-float (two limbs if NLIMB=2). The trailing nsmall fragments skip the first
// stage and are added cheaply (for the condition and the error see tfAddSmall in sfpu_tf_proc.h)
template <uint32_t NLIMB, class W, class C>
ALWI void accumulate(W& w, uint32_t nrp, uint32_t nsmall, const C& c, uint32_t i) {
    using namespace dst;
    for (uint32_t t = 0; t < nrp; t++) {
        w.Cpy(keep, term); w.MulS(term, c.frag(t, i));
        if (t >= nrp - nsmall) {
            sfpu_proc::tfAddSmall<NLIMB>(w);
        } else {
            sfpu_proc::tfAddS<NLIMB>(w);
        }
    }
}

template <uint32_t N, uint32_t SMALL, class Scalar, uint32_t T = 0, class W, class C>
ALWI void accumulate_fused(W& w, const C& c, uint32_t i) {
    using namespace dst;
    constexpr bool small = T >= N - SMALL;
    const Scalar f = c.frag(T, i);
    if constexpr (T + 1 == N) {
        w.Cpy(keep, term); w.MulS(term, f);
        if constexpr (small) sfpu_proc::tfAddSmall<3>(w);
        else                 sfpu_proc::tfAddS<3>(w);
    } else {
        constexpr uint32_t a = small ? acc_mid : acc_hi;
        w.AddMul(a, keep, f, tmp0);
        w.Sub(tmp0, a, tmp1); w.Sub(tmp0, tmp1, tmp2);
        w.Sub(a, tmp2, tmp2); w.SubMul(tmp1, keep, f, tmp1);
        w.Sub(tmp2, tmp1, term); w.Cpy(tmp0, a);
        if constexpr (small) w.Add(acc_lo, term, acc_lo);
        else                 sfpu_proc::tfAddSmall<3>(w);
        accumulate_fused<N, SMALL, Scalar, T + 1>(w, c, i);
    }
}

// Drops the integer part of a0 at every modulus (a0 -= round(a0); for the reason see kernel_main in
// recon_crt.cpp)
template <class W>
ALWI void drop_integer(W& w) {
    using namespace dst;
    w.Cpy(acc_hi, term); w.Rnd(term); w.Sub(acc_hi, term, acc_hi);
}

}  // namespace crt_proc

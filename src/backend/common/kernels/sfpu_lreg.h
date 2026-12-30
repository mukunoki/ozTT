// SPDX-License-Identifier: Apache-2.0
// Blackhole local-register operations shared by splitting, composition and reconstruction.
#pragma once

#include "sfpu_tf.h"

#ifdef TRISC_MATH
#include "sfpi.h"

struct LregDev {
    using V = sfpi::impl_::sfpu_t;
    struct SplConst {};
    static constexpr SplConst SPL{};
    static constexpr bool FUSE = true;
    V r[8];

    ALWI static V con(float s) { return sfpi::vFloat(s).get(); }
    template <class T, class = std::enable_if_t<std::is_integral_v<T>>>
    ALWI static V con(T bits) { return sfpi::vFloat(fbf((uint32_t)bits)).get(); }
    ALWI static V con(const sfpi::vFloat& v) { return v.get(); }
    ALWI static V con(SplConst) { return sfpi::vFloat(sfpi::vConstFloatPrgm2).get(); }

    ALWI void Add(uint32_t a, uint32_t b, uint32_t o) { r[o] = (sfpi::vFloat(r[a]) + sfpi::vFloat(r[b])).get(); }
    ALWI void Sub(uint32_t a, uint32_t b, uint32_t o) { r[o] = (sfpi::vFloat(r[a]) - sfpi::vFloat(r[b])).get(); }

    ALWI static V mul(const V& a, const V& b) { return __builtin_rvtt_sfpmad(a, b, sfpi::vFloat(sfpi::vConst0).get(), 0); }
    ALWI void Mul(uint32_t a, uint32_t b, uint32_t o) { r[o] = mul(r[a], r[b]); }

    template <class T> ALWI void SubMul(uint32_t d, uint32_t s, const T& m, uint32_t o) {
        r[o] = (sfpi::vFloat(r[d]) - sfpi::vFloat(r[s]) * sfpi::vFloat(con(m))).get();
    }
    template <class T> ALWI void AddMul(uint32_t a, uint32_t s, const T& c, uint32_t o) {
        r[o] = (sfpi::vFloat(r[a]) + sfpi::vFloat(r[s]) * sfpi::vFloat(con(c))).get();
    }
    ALWI void Cpy(uint32_t s, uint32_t d) { r[d] = r[s]; }
    template <class T> ALWI void MulS(uint32_t d, const T& s) {

        if (is_pow2_const(s)) r[d] = (sfpi::vFloat(r[d]) * sfpi::vFloat(con(s))).get();
        else                  r[d] = mul(r[d], con(s));
    }

    ALWI static constexpr bool pow2_bits(uint32_t b) { return (b & 0x7FFFFFu) == 0u && (b & 0x7F800000u) != 0u; }
    ALWI static bool is_pow2_const(float s) { return __builtin_constant_p(s) && pow2_bits(__builtin_bit_cast(uint32_t, s)); }
    template <class T, class = std::enable_if_t<std::is_integral_v<T>>>
    ALWI static bool is_pow2_const(T bits) { return __builtin_constant_p(bits) && pow2_bits((uint32_t)bits); }
    ALWI static bool is_pow2_const(const sfpi::vFloat&) { return false; }
    ALWI static bool is_pow2_const(SplConst) { return false; }
    template <class T> ALWI void AddS(uint32_t d, T s) { r[d] = (sfpi::vFloat(r[d]) + sfpi::vFloat(con(s))).get(); }
    ALWI void Set(uint32_t d, float s) { r[d] = con(s); }
    ALWI void Rnd(uint32_t d) { r[d] = round_int(r[d]).get(); }
    ALWI static sfpi::vFloat round_int(const sfpi::vFloat& x) {
        const sfpi::vFloat t = x + sfpi::vConstFloatPrgm0;
        return t - sfpi::vConstFloatPrgm0;
    }
    ALWI void Ltz(uint32_t d) {
        sfpi::vFloat o = 0.0f;
        v_if (sfpi::vFloat(r[d]) < 0.0f) { o = 1.0f; } v_endif;
        r[d] = o.get();
    }
    ALWI void FinalFts(uint32_t a, uint32_t b, uint32_t s, uint32_t t, uint32_t w1, uint32_t /*w2*/) {
        sfpu_proc::FastTwoSum(*this, a, b, s, t, w1);
    }
    ALWI void SmallTwoSum() { sfpu_proc::SmallTwoSum(*this); }

    ALWI void ld(uint32_t o, uint32_t t) { r[o] = sfpi::vFloat(sfpi::dst_reg[(int)(t * 32)]).get(); }
    ALWI void st(uint32_t o, uint32_t t) { sfpi::dst_reg[(int)(t * 32)] = sfpi::vFloat(r[o]); }
};

ALWI void lreg_const1(float v) { sfpi::vConstFloatPrgm1 = v; }
ALWI void lreg_const2(float v) { sfpi::vConstFloatPrgm2 = v; }
#define LREG_C1 sfpi::vFloat(sfpi::vConstFloatPrgm1)
#define LREG_C2 sfpi::vFloat(sfpi::vConstFloatPrgm2)

template <uint32_t RDX>
ALWI void lreg_radix_const() {
    if constexpr (!sfpu_proc::radix_is_pow2(RDX)) { lreg_const1(fbf(RDX)); lreg_const2(fbf(SfpuDev::SPL)); }
}
template <uint32_t RDX>
ALWI void lreg_mul_radix(LregDev& w) {
    if constexpr (sfpu_proc::radix_is_pow2(RDX)) sfpu_proc::tfMulP2(w, RDX);
    else                                         sfpu_proc::tfMulR(w, LREG_C1);
}

template <class F>
ALWI void lreg_rows(F&& body) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        LregDev w;
        body(w);
        sfpi::dst_reg++;
    }
}

#define LREG_RUN(fn)                                                                          \
    do {                                                                                      \
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();                               \
        sfpi::vConstFloatPrgm0 = 12582912.0f;                                                 \
        _llk_math_eltwise_unary_sfpu_params_(fn, 0u, VectorMode::RC);                         \
    } while (0)
#else
#define LREG_RUN(fn) do {} while (0)
#endif

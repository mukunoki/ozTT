// SPDX-License-Identifier: Apache-2.0
// Bit-exact assembly of an FP64 word pair from the compensated limbs.
// Apply the scale as an exponent adjustment and round the retained significand once.
#pragma once

#include <cstdint>

constexpr uint32_t F64_ASM_REDO = 0x7FFFFFFFu;

namespace f64_asm {

constexpr uint32_t T_HI = 0, T_MID = 1, T_LO = 2, T_DA = 3, T_DB = 4, T_OUT_LO = 5, T_OUT_HI = 6;

constexpr uint32_t S_A0 = T_DA, S_A1 = T_DB, S_A2 = T_OUT_LO, S_C = T_OUT_LO, S_SGN = T_OUT_HI, S_EB = 7;

constexpr int32_t exp_base(int32_t qw, bool frac, bool pow2w) { return qw + (frac ? 962 : pow2w ? 960 : 961); }

template <class I> inline __attribute__((always_inline)) typename I::V m30(const typename I::V& x) {
    return I::template shr<2>(I::template shl<2>(x));
}

template <class I, class Io>
inline __attribute__((always_inline)) void norm_tf(Io& io, typename I::V& a, typename I::V& b, typename I::V& e) {
    using V = typename I::V;
    e = I::ex(io.ld(T_HI));
    V lo, top;
    {
        V M = I::man(io.ld(T_MID));
        I::neg_if_neg(io.ld(T_MID) ^ io.ld(T_HI), M);
        const V em = I::ex(io.ld(T_MID));
        V s = em - e + 37;
        I::clear_if_zero(em, M, s);
        io.st(S_EB, (e - 1) | s | (I::con(29) - s));
        lo = m30<I>(I::shv(M, s));
        top = I::sarv(M, s - 30);
    }
    top = top + I::template shl<7>(I::man(io.ld(T_HI)));
    {
        V M = I::man(io.ld(T_LO));
        const V el = I::ex(io.ld(T_LO));
        V s = el - e + 37;
        I::clear_if_zero(el, M, s);
        io.st(S_EB, io.ld(S_EB) | (I::con(0) - s));
        I::set_if_neg(s + 31, s, (uint32_t)-31);
        M = I::shv(M, s);
        I::neg_if_neg(io.ld(T_LO) ^ io.ld(T_HI), M);
        lo = lo + M;
    }
    top = top + I::template sar<30>(lo);
    lo = m30<I>(lo);
    io.st(S_EB, io.ld(S_EB) | top | (top - 1));
    const V z = I::lz(top);
    e = e - z;
    io.st(S_SGN, io.ld(T_HI));
    b = m30<I>(I::shv(lo, z));
    a = I::shv(top, z) | I::shv(lo, z - 30);
}

template <class I, class Io>
inline __attribute__((always_inline)) void fixed_term(Io& io, uint32_t t, int32_t w, typename I::V& M, typename I::V& s) {
    M = I::man(io.ld(t));
    I::neg_if_neg(io.ld(t), M);
    const typename I::V e = I::ex(io.ld(t));
    s = e - (60 + 30 * w);
    I::clear_if_zero(e, M, s);
}

template <class I, class Io>
inline __attribute__((always_inline)) void norm_frac(Io& io, typename I::V& a, typename I::V& b, typename I::V& e) {
    using V = typename I::V;
    V top, c;
    {
        V M, s;
        fixed_term<I>(io, T_LO, 0, M, s);
        io.st(S_EB, s | (I::con(29) - s));
        c = m30<I>(I::shv(M, s));
        b = I::sarv(M, s - 30);
    }
    io.st(S_C, c);
    {
        V M, s;
        fixed_term<I>(io, T_MID, 1, M, s);
        io.st(S_EB, io.ld(S_EB) | s | (I::con(29) - s));
        b = b + m30<I>(I::shv(M, s));
        top = I::sarv(M, s - 30) + I::template sar<30>(b);
        b = m30<I>(b);
    }
    {
        V M, s;
        fixed_term<I>(io, T_HI, 1, M, s);
        io.st(S_EB, io.ld(S_EB) | s | (I::con(37) - s));
        V t = m30<I>(I::shv(M, s));
        s = s - 30;
        I::clear_if_nonneg(s, t);
        b = b + t;
        top = top + I::sarv(M, s);
    }
    top = top + I::template sar<30>(b);
    b = m30<I>(b);

    io.st(S_SGN, top);
    c = io.ld(S_C);
    I::neg3_if_neg(top, b, c);

    e = I::con(126);
    I::raise_if_small(top, b, c, e);
    io.st(S_C, c);
    io.st(S_EB, io.ld(S_EB) | (top - 2));
    const V z = I::lz(top);
    e = e - z;
    io.st(S_EB, io.ld(S_EB) | (I::con(123) - e));
    const V y = z - 30;
    a = I::shv(top, z) | I::shv(b, y);
    b = m30<I>(I::shv(b, z)) | I::shv(io.ld(S_C), y);
    io.st(S_C, m30<I>(I::shv(io.ld(S_C), z)));
}

template <class I, class Io>
inline __attribute__((always_inline)) void finish(Io& io, typename I::V& hi, typename I::V& lo, const typename I::V& up,
                                                  const typename I::V& bad) {
    lo = lo + up;
    I::add_if_zero(lo, hi, up);
    io.st(T_OUT_LO, lo);
    hi = hi | I::template shl<31>(I::template shr<31>(io.ld(S_SGN)));
    I::set_if_neg(bad, hi, F64_ASM_REDO);
    io.st(T_OUT_HI, hi);
}

template <class I, class Io>
inline __attribute__((always_inline)) void pack_pow2(Io& io, const typename I::V& a, const typename I::V& b, typename I::V& eb) {
    using V = typename I::V;
    const V bad = io.ld(S_EB) | (eb - 1) | (I::con(2045) - eb);
    V hi = I::template shr<11>(a) + I::template shl<20>(eb - 1);
    V lo = I::template shl<21>(a) | I::template shr<9>(b);
    finish<I>(io, hi, lo, I::template shr<31>(I::template shl<23>(b)), bad);
}

template <class I, bool HAS_C, class Io>
inline __attribute__((always_inline)) void store_limbs(Io& io, const typename I::V& a, const typename I::V& b, typename I::V& eb) {
    using V = typename I::V;
    I::set_if_neg(io.ld(S_EB), eb, (uint32_t)-1);
    io.st(S_EB, eb);
    V a0 = I::template shr<9>(I::template shl<11>(b));
    if constexpr (HAS_C) a0 = a0 | I::template shr<28>(io.ld(S_C));
    io.st(S_A0, a0);
    io.st(S_A1, I::template shr<9>(I::template shl<18>(a)) | I::template shr<21>(b));
    io.st(S_A2, I::template shr<14>(a));
}

template <class I, class Io, class W>
inline __attribute__((always_inline)) void pack_mul(Io& io, const W& w0, const W& w1, const W& w2) {
    using V = typename I::V;
    V r3, r4, r5;
    {
        const V a0 = io.ld(S_A0), a1 = io.ld(S_A1), a2 = io.ld(S_A2);
        V t = I::mhi(a0, w0);
        t = t + I::mlo(a0, w1); t = t + I::mlo(a1, w0);
        t = I::template shr<23>(t);
        t = t + I::mhi(a0, w1); t = t + I::mhi(a1, w0); t = t + I::mlo(a0, w2); t = t + I::mlo(a1, w1); t = t + I::mlo(a2, w0);
        t = I::template shr<23>(t);
        t = t + I::mhi(a0, w2); t = t + I::mhi(a1, w1); t = t + I::mhi(a2, w0); t = t + I::mlo(a1, w2); t = t + I::mlo(a2, w1);
        r3 = I::template shr<9>(I::template shl<9>(t));
        t = I::template shr<23>(t);
        t = t + I::mhi(a1, w2); t = t + I::mhi(a2, w1); t = t + I::mlo(a2, w2);
        r4 = I::template shr<9>(I::template shl<9>(t));
        r5 = I::template shr<23>(t) + I::mhi(a2, w2);
    }

    const V n = I::con(1) - I::template shr<12>(r5);
    {
        const V y = n - 23;
        r5 = I::shv(r5, n) + I::shv(r4, y);
        r4 = I::shv(r4, n) | I::shv(r3, y);
        r3 = I::shv(r3, n);
    }
    V eb = io.ld(S_EB) - n;
    V hi = I::template shl<8>(r5) + I::template shr<24>(I::template shl<9>(r4));
    V lo = I::template shl<17>(r4) | I::template shr<15>(I::template shl<9>(r3));
    eb = eb - 1;
    hi = hi + I::template shl<20>(eb);
    finish<I>(io, hi, lo, I::template shr<31>(I::template shl<26>(r3)), eb | (I::con(2044) - eb));
}

template <class I, bool FRAC, bool POW2W, class Io, class W>
inline __attribute__((always_inline)) void assemble(Io& io, int32_t ebase, const W& w0, const W& w1, const W& w2) {
    static_assert(!(FRAC && POW2W), "Scheme II uses general scaling");
    {
        typename I::V a, b, e;
        if constexpr (FRAC) norm_frac<I>(io, a, b, e); else norm_tf<I>(io, a, b, e);
        e = e - io.ld(T_DA); e = e - io.ld(T_DB); e = e + ebase;
        if constexpr (POW2W) pack_pow2<I>(io, a, b, e); else store_limbs<I, FRAC>(io, a, b, e);
    }
    if constexpr (!POW2W) pack_mul<I>(io, w0, w1, w2);
}

}

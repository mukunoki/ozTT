// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 再構成の出口の FP64 の組み立てを SFPU で行う（計算カーネルの側．尾崎スキーム I・II 共通）
// ---------------------------------------------------------------------------
// 再構成の計算カーネルが limb 3 本（DST のタイル 0..2）を作り終えた所で f64_asm_tile を呼ぶと，ライタが CB_ASM_DLT に積んだ
// 行・列の指数差分 2 枚を読み，FP64 の下位語・上位語を DST のタイル（f64_asm_proc.h の T_*）に作る．
// f64_asm_pack がその 2 枚を整数のまま CB_ASM_OUT へ出す（下位語，上位語の順）．limb 3 本も従来どおり出す：上位語が印
// F64_ASM_REDO の要素を，ライタが limb から計算し直すためである（f64_asm_writer.h）．手続きと条件は f64_asm_proc.h．
//
// 32 要素ごとに，3 本を重ねて先頭をそろえ，W を掛けて丸めるまでを続けて行う．途中の値は DST の空いているタイルへ退避する
// （同時に生きている値が LReg の 8 本を超えるとコンパイルが止まる）．
#include "sfpu_lreg.h"
#include "f64_asm_proc.h"
#include "f64_asm_args.h"
#include "api/compute/pack.h"

struct F64AsmConst { int32_t ebase; uint32_t w0, w1, w2; };   // 指数の定数（exp_base に 2sh を足したもの）と W の 23 bit の語
// W の仮数（64 bit）は計算カーネルの実行時引数から受け取る
ALWI F64AsmConst f64_asm_const(int32_t ebase, uint32_t Whi, uint32_t Wlo) {
    return {ebase, Wlo & 0x7FFFFFu, ((Whi << 9) | (Wlo >> 23)) & 0x7FFFFFu, Whi >> 14};
}

#ifdef TRISC_MATH
// f64_asm_proc.h の演算のラッパ（1 つの値が SFPU の 32 要素）
struct SfpuInt {
    using V = sfpi::vUInt;
    ALWI static V con(uint32_t x) { return V(x); }
    template <int n> ALWI static V shl(const V& x) { return x << (unsigned)n; }
    template <int n> ALWI static V shr(const V& x) { return x >> (unsigned)n; }
    template <int n> ALWI static V sar(const V& x) { return sfpi::as<V>(sfpi::shft(sfpi::as<sfpi::vInt>(x), -n)); }
    ALWI static V shv(const V& x, const V& n)  { return sfpi::shft(x, sfpi::as<sfpi::vInt>(n)); }
    ALWI static V sarv(const V& x, const V& n) { return sfpi::as<V>(sfpi::shft(sfpi::as<sfpi::vInt>(x), sfpi::as<sfpi::vInt>(n))); }
    ALWI static V mlo(const V& a, const V& b) { return sfpi::fractional_mul(a, b, sfpi::FractionalHalf::Low); }
    ALWI static V mhi(const V& a, const V& b) { return sfpi::fractional_mul(a, b, sfpi::FractionalHalf::High); }
    ALWI static V lz(const V& x)  { return __builtin_rvtt_sfplz(x.get(), sfpi::SFPLZ_MOD1_CC_NONE); }
    ALWI static V ex(const V& u)  { return sfpi::as<V>(sfpi::exexp(sfpi::as<sfpi::vFloat>(u), sfpi::ExponentMode::NoDebias)); }
    ALWI static V man(const V& u) { return sfpi::exman(sfpi::as<sfpi::vFloat>(u), sfpi::MantissaMode::WithUnitBit); }
    ALWI static void neg_if_neg(const V& c, V& x) {
        v_if (sfpi::as<sfpi::vInt>(c) < 0) { x = sfpi::as<V>(-sfpi::as<sfpi::vInt>(x)); } v_endif;
    }
    ALWI static void set_if_neg(const V& c, V& x, uint32_t k) { v_if (sfpi::as<sfpi::vInt>(c) < 0) { x = k; } v_endif; }
    ALWI static void clear_if_zero(const V& c, V& x, V& y) { v_if (sfpi::as<sfpi::vInt>(c) == 0) { x = 0u; y = 0u; } v_endif; }
    ALWI static void clear_if_nonneg(const V& c, V& x) { v_if (sfpi::as<sfpi::vInt>(c) >= 0) { x = 0u; } v_endif; }
    ALWI static void neg3_if_neg(V& t, V& b, V& c) {
        v_if (sfpi::as<sfpi::vInt>(t) < 0) {
            c = V(0u) - c;                          // 下の語から順に，借りを 30 bit の算術右シフトで送る
            b = sar<30>(c) - b;
            t = sar<30>(b) - t;
            c = (c << 2u) >> 2u; b = (b << 2u) >> 2u;
        } v_endif;
    }
    ALWI static void raise_if_small(V& t, V& b, V& c, V& e) {
        v_if (sfpi::as<sfpi::vInt>(t) < 2) { t = (t << 30u) | b; b = c; c = 0u; e = e - 30; } v_endif;
    }
    ALWI static void add_if_zero(const V& c, V& x, const V& y) { v_if (sfpi::as<sfpi::vInt>(c) == 0) { x = x + y; } v_endif; }
};
// DST のタイル t の今の 32 要素を 32 bit の語のまま読み書きする
struct SfpuIo {
    ALWI static sfpi::vUInt ld(uint32_t t) { return sfpi::vUInt(sfpi::dst_reg[(int)(t * 32)]); }
    ALWI static void st(uint32_t t, const sfpi::vUInt& v) { sfpi::dst_reg[(int)(t * 32)] = v; }
};

template <bool FRAC, bool POW2W>
__attribute__((noinline)) void lreg_f64_asm(const F64AsmConst& k) {
    using I = SfpuInt; using V = I::V;
    const auto face = [&] {
        if constexpr (!POW2W) {   // W の語は SFPU の定数レジスタに置く
            sfpi::vConstIntPrgm0 = (int)k.w0; sfpi::vConstIntPrgm1 = (int)k.w1; sfpi::vConstIntPrgm2 = (int)k.w2;
        }
#pragma GCC unroll 0
        for (int d = 0; d < 8; ++d) {
            SfpuIo io;
            f64_asm::assemble<I, FRAC, POW2W>(io, k.ebase, sfpi::as<V>(sfpi::vInt(sfpi::vConstIntPrgm0)),
                                              sfpi::as<V>(sfpi::vInt(sfpi::vConstIntPrgm1)), sfpi::as<V>(sfpi::vInt(sfpi::vConstIntPrgm2)));
            sfpi::dst_reg++;
        }
    };
    LREG_RUN(face);
}
#endif

// limb 3 本（DST のタイル 0..2．壊さない）から FP64 の 2 語を作る．tile_regs_commit の前に呼ぶ
template <bool FRAC, bool POW2W>
ALWI void f64_asm_tile(const F64AsmConst& k) {
    constexpr auto cb_dlt = tt::CBIndex(f64_asm_args::CB_ASM_DLT);
    cb_wait_front(cb_dlt, 2);
    copy_tile_to_dst_init_short(cb_dlt);
    copy_tile(cb_dlt, 0, f64_asm::T_DA); copy_tile(cb_dlt, 1, f64_asm::T_DB);
    cb_pop_front(cb_dlt, 2);
    MATH((lreg_f64_asm<FRAC, POW2W>(k)));
}
// limb を出した後に呼ぶ（ライタは CB_ASM_OUT を待ってから limb も読む）
ALWI void f64_asm_pack() {
    constexpr auto cb_out = tt::CBIndex(f64_asm_args::CB_ASM_OUT);
    cb_reserve_back(cb_out, 2);
    pack_reconfig_data_format(cb_out);
    pack_tile(f64_asm::T_OUT_LO, cb_out);
    pack_tile(f64_asm::T_OUT_HI, cb_out);
    cb_push_back(cb_out, 2);
}

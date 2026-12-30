// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 尾崎スキーム I：再構成の Horner の LReg 版（recon_tf_i32in.cpp・recon_tf_f32in.cpp が共有する）
// ---------------------------------------------------------------------------
//   acc = P_0；d = 1..ndiag-1 について acc = acc * radix + P_d     （acc は triple-float）
//
// タイル演算の版（それぞれの kernel_main）と演算の列も結果も同じで，32 要素ごとに LReg の上で続けて計算する
// （common/kernels/sfpu_lreg.h）．acc は DST のタイル 0..2 に，対角の部分和は残りのタイル 3..7 に GRP 枚ずつ載せ，
// 1 回の acquire の中で載せ替えながら ndiag 枚まで進む．
//
// 部分和の読み方は In（取り込む側の型．中身は MATH のスレッドだけで使う）で渡す：
//   In::value(raw)            1 つの FP32 で厳密に表せる部分和（先頭の NSINGLE 本．FP32 の部分積では全部）
//   In::hi(raw)・In::lo(raw)  Int32 を厳密な FP32 2 本に分けたもの（NSINGLE 本より後）
#include <type_traits>
#include <utility>
#include "../../common/kernels/sfpu_lreg.h"
#include "recon_pack.h"

constexpr uint32_t HORNER_GRP = 5;                       // 1 度に載せる対角の枚数
constexpr uint32_t HORNER_IN  = 3;                       // その先頭のタイル

#ifdef TRISC_MATH
// 載せてある N 枚ぶんの段を進める．FIRST なら acc は空から始める．先頭の NS 枚は In::value で読む．
// 同じ引数の組は 1 つの関数を呼ぶ（対角の多い BFP2_b で機械語が枚数に比例して増えないように，展開させない）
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
                if (!init) lreg_mul_radix<RDX>(w);                  // Horner の 1 段：acc *= radix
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

// 対角 d0 から載せる組のうち，先頭の何枚が近道（In::value）で読めるか
constexpr uint32_t horner_nsingle(uint32_t d0, uint32_t n, uint32_t nsingle) {
    const uint32_t s = nsingle > d0 ? nsingle - d0 : 0u;
    return s < n ? s : n;
}
// 対角 G*HORNER_GRP から 1 組ぶんを載せて進める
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
// 対角 NDIAG 枚（cb_in の先頭から）を畳んで，acc を DST のタイル 0..2 に残す．tile_regs_acquire の後に呼ぶ
template <uint32_t NDIAG, uint32_t NSINGLE, uint32_t RDX, class In>
ALWI void horner_all(tt::CBIndex cb_in) {
    horner_groups<NDIAG, NSINGLE, RDX, In>(cb_in, std::make_integer_sequence<uint32_t, (NDIAG + HORNER_GRP - 1) / HORNER_GRP>{});
}

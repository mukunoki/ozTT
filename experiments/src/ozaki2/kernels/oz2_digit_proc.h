// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 尾崎スキーム II のスライサの手続き：A' の桁 -> 法の剰余 -> 剰余の桁（演算のラッパの型 W を取るテンプレート）
// ---------------------------------------------------------------------------
// タイル演算の版（SfpuDev）と LReg の版（LregDev．common/kernels/sfpu_lreg.h）が同じものを組む．方式 (A)〜(F) の意味と
// 桁の大きさは modslice_digit.cpp の冒頭，剰余の大きさの条件は oz2_digits.h の oz2_residue にある．
// レジスタの番号は W の中のもので，剰余は reg2 に置く．
#include <cstdint>
#include "../../common/kernels/sfpu_tf_proc.h"

namespace oz2_proc {

// 桁から剰余 reg2 を作る．ld(r, j) は桁 d_j を reg r へ読む（タイル演算の版は先にまとめて読んであるので何もしない．LReg の
// 版は使う直前に DST から読み，同時に生きる値を減らす）．c[j] = 2^((j+1)*G) mod m．作業 reg 0,1,3,4,7
template <uint32_t ND, class W, class M, class R, class L>
ALWI void residue(W& w, const M& m, const R& rinv, const float* c, L&& ld) {
    using sfpu_proc::ModRound; using sfpu_proc::AddMul;   // 桁と重みの積は整数で 2^24 以下（oz2_digits.h の大きさの条件）
    ld(2, 0); ld(7, 1); ModRound(w, 7, 7, 4, m, rinv); AddMul(w, 2, 7, c[0], 2);
    ld(1, 2); ModRound(w, 1, 1, 4, m, rinv); AddMul(w, 2, 1, c[1], 2);
    if constexpr (ND >= 4) {                                // 先に畳まないと 2^24 を超える
        ModRound(w, 2, 2, 4, m, rinv);
        if constexpr (ND >= 5) {                            // d4 の項を足してもう 1 度畳む
            ld(3, 4); ModRound(w, 3, 3, 4, m, rinv); AddMul(w, 2, 3, c[3], 2);
            ModRound(w, 2, 2, 4, m, rinv);
        }
        ld(0, 3); ModRound(w, 0, 0, 4, m, rinv); AddMul(w, 2, 0, c[2], 2);
    }
    ModRound(w, 2, 2, 4, m, rinv);                          // |r| <= floor(m/2)+1 へ
}

// 方式 (D) の 1 段：下位の桁 x = cur - q*round(cur/q) を reg x へ，cur（reg2）<- round(cur/q)．作業 reg 6,7
template <class W>
ALWI void split_bal_step(W& w, uint32_t x, float q, float qinv) {
    w.Cpy(2, 6); w.MulS(6, qinv); w.Rnd(6);                 // h = round(cur/q)
    w.Cpy(6, 7); sfpu_proc::SubMul(w, 2, 7, q, x);          // x = cur - q*h
    w.Cpy(6, 2);                                            // cur <- h
}
// 方式 (A)・(C)・(E の前半)：最近接丸めの平衡桁．hi = round(r/q) -> reg6，lo = r - q*hi -> reg5．作業 reg4
template <class W>
ALWI void split_round(W& w, float q, float qinv) {
    w.Cpy(2, 6); w.MulS(6, qinv); w.Rnd(6);
    w.Cpy(6, 4); sfpu_proc::SubMul(w, 2, 4, q, 5);
}
// 方式 (B)：切り上げの Karatsuba 桁．h = sign(r)*ceil(|r|/q) -> reg6，l = r - q*h -> reg5，s = h + l -> reg7．
// 符号を括り出した h = round((r + sign(r)*(q/2-0.5))/q) をそのまま計算する（sign(r) は Ltz から作る）．作業 reg4
template <class W>
ALWI void split_kar(W& w, float q, float qinv) {
    w.Cpy(2, 4); w.Ltz(4); w.MulS(4, -2.f); w.AddS(4, 1.f);   // sgn = ±1
    w.MulS(4, q * 0.5f - 0.5f);                               // sgn*(q/2-0.5)
    w.Add(2, 4, 6); w.MulS(6, qinv); w.Rnd(6);
    w.Cpy(6, 4); sfpu_proc::SubMul(w, 2, 4, q, 5);
    w.Add(6, 5, 7);
}

// --- 合成段（oz2_compose.cpp）：桁積 P（reg0）に係数を掛けて総和 reg6 へ足す．first なら総和の最初の項．作業 reg 4,5 --------
// 桁積を先に法へ畳む方式（fold_first=1）．b = c_j
template <class W, class M, class R>
ALWI void compose_fold(W& w, bool first, const M& m, const R& rinv, float b) {
    sfpu_proc::ModRound(w, 0, 0, 4, m, rinv);              // t_j = P_j mod m（対称剰余）
    if (first) { w.MulS(0, b); w.Cpy(0, 6); }              // c_j * t_j（整数で 2^22 以下）
    else       sfpu_proc::AddMul(w, 6, 0, b, 6);
}
// 桁積を 2^12 の上位と下位に分け，係数を法で畳んだ定数を直接当てる方式（fold_first=0）．a = c_j*2^12 mod m，b = c_j mod m
template <class W>
ALWI void compose_split(W& w, bool first, float a, float b, float split, float split_inv) {
    w.Cpy(0, 4); w.MulS(4, split_inv); w.Rnd(4);           // hi = round(P_j / 2^12)
    w.Cpy(4, 5); sfpu_proc::SubMul(w, 0, 5, split, 5);     // lo = P_j - hi*2^12
    w.MulS(4, a); sfpu_proc::AddMul(w, 4, 5, b, 4);        // c_j*P_j ≡ hi*A_j + lo*B_j（どれも整数で 2^22 以下）
    if (first) w.Cpy(4, 6); else w.Add(6, 4, 6);
}

}  // namespace oz2_proc

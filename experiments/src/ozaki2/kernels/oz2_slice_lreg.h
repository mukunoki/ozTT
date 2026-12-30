// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 尾崎スキーム II のスライサの LReg 版の枠（INT8 経路と桁分割の 7 経路が共用する）
// ---------------------------------------------------------------------------
// タイル演算の版（oz2_digits.h の oz2_make_digits と法ごとの acquire）との違いは 3 つで，演算の列と結果は同じ：
//   ・FP64 の分割・A' の桁・剰余・剰余の桁を，32 要素ごとに LReg の上で続けて計算する（common/kernels/sfpu_lreg.h・
//     slice_lreg.h）．残差を CB へ退避して読み戻す往復が無い
//   ・1 回の acquire で複数の法を作る．A' の桁 d_j は DST のタイル j（j = 0..ND-1）に置いたまま，出力の平面を残りの
//     タイルへ順に置く．1 回に入りきらない分は，桁を CB へ 1 度だけ書いておき，次の acquire で読み直して続ける
//   ・計算カーネルの初期化（init_sfpu）は最初に 1 回だけ行う．読む CB はどれも同じ形式で，パッカは CB が変わるたびに設定し直す
//
// 出力の平面の置き場は ND, ND+1, .., 7, 0, 1, .., ND-1 の順に使う．桁のタイル（0..ND-1）へ書いてよいのは，桁をもう読まない
// 最後の法だけである（1 つの法の中では，32 要素ごとに桁を読み終えてから平面を書く）．
#include "oz2_digits.h"
#include "oz2_digit_proc.h"
#include "../../common/kernels/slice_lreg.h"

constexpr uint32_t OZ2_FREE = 8 - OZ2_NDIGIT;       // 桁を残したまま平面に使えるタイルの枚数
ALWI constexpr uint32_t oz2_plane_tile(uint32_t n) { return (OZ2_NDIGIT + n) & 7u; }   // n 番目の平面の置き場

#ifdef TRISC_MATH
// 入力の 3 枚（DST のタイル 0..2）から A' の桁を作り，d_j をタイル j へ置く（oz2_make_digits と同じ演算の列）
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
// 法 1 つぶん：桁から剰余 r[2] を作り，body(w) で平面にして書く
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

// 法 s 本を 1 回の acquire ずつに分ける：first[b] = 回 b の先頭の法（first[nb] = s）．np[i] は法 i の平面の枚数（5 以下）．
// 回 0 は，続きがあれば桁を書き出すまで残すので，桁のタイルへは書けない．先頭の法の平面が空き（OZ2_FREE 枚）に入らなければ回 0 は
// 桁を作るだけの空の回になるので，回数は最大で s+1，first の要素は s+2 個になる（BFP2_b の 24 本，b=83 で実際に起きる）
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

// スライサの本体．slice(i, off) は法 i の平面を oz2_plane_tile(off) から順に書く（MATH のスレッドで効く）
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
            if (b == 0 && nb > 1) {                          // 続きの回のために桁を書き出す（上位の桁から．oz2_digits_copy の並び）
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

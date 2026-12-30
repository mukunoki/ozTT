// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// FP64 -> triple-float の分割を SFPU で行う版（スライサの LReg 版の入口．尾崎スキーム I・II 共通）
// ---------------------------------------------------------------------------
// 従来はリーダの RISC-V が 1 要素ずつ整数演算で割り（f64_tf.h の split_f64．約 72 サイクル／要素），計算カーネルが残りの
// 5 演算で 3 本組にしていた（slice_tf_core.h の tf_load_f64）．スライサの演算を LReg の上で回す（sfpu_lreg.h）と，
// スライス段の時間はほとんどこの割る処理になる．split_f64 はビットのシフト・整数の加算・条件つきの 0 だけでできているので，
// 同じ手続きを SFPU の整数命令で 32 要素ずつ行う．リーダの仕事は，FP64 のタイルを上位語のタイルと下位語のタイルに
// 並べ替えること（slice_f64_reader.cpp の RAW）だけになる．
//
// 入力の CB（リーダが積む．番号は slice_f64_args.h）：どれも 32 bit の語をそのまま運ぶ 1 枚で，
//   CB_HI  FP64 の上位語 w1    CB_BRAW  下位語 w0    CB_SCALE  指数差分 d（Int32）    CB_CRAW は使わない
//
// 結果は split_f64 + tf_load_f64 とビット単位で同じ 3 本組になる：
//   hi    符号 | (指数 + 仮数の上位 30 bit を最近接で 23 bit に丸めた値)．丸め上がりで 2^23 になると，足し算の桁上がりが
//         そのまま指数を 1 進める（split_f64 はこの場合を分けて書いている）
//   mid   b * s，lo = c * s * 2^-7 で，b・c・s は split_f64 と同じ値
// 指数の範囲：hi・s は，指数欄が 1 より小さければ 0（split_f64 と同じ）．ただし hi の指数欄がちょうど 0 で丸め上がると，split_f64 は
// 2^-126，ここでは 0 になる．f64_tf.h の保証する範囲（2^-72 以上）の外で，違いが届く桁まで切り出す構成は無い．上側（指数欄が 255 以上）は調べない：正規化後の値は
// 2^20 以下なので起こらない（f64_tf.h の「適用範囲」）．FP64 の 0 と非正規化数（指数欄 E = 0）は，|d| < 800 なら指数欄が負に
// なって 0 に潰れる（d は行／列の最大値の指数と寄せる位置から作るので高々 200 程度）．
#include "sfpu_lreg.h"
#include "slice_f64_args.h"
#include "api/compute/pack.h"

constexpr auto cb_raw_w1 = tt::CBIndex(slice_f64_args::CB_HI);
constexpr auto cb_raw_w0 = tt::CBIndex(slice_f64_args::CB_BRAW);
constexpr auto cb_raw_d  = tt::CBIndex(slice_f64_args::CB_SCALE);

ALWI void raw_wait_input() { cb_wait_front(cb_raw_w1, 1); cb_wait_front(cb_raw_w0, 1); cb_wait_front(cb_raw_d, 1); }
ALWI void raw_pop_input()  { cb_pop_front(cb_raw_w1, 1);  cb_pop_front(cb_raw_w0, 1);  cb_pop_front(cb_raw_d, 1); }
// 入力の 3 枚を DST の acc_hi（w1）・acc_mid（w0）・acc_lo（d）へ写す．3 つの CB は同じ形式なので設定は 1 回でよい
ALWI void raw_copy_input() {
    copy_tile_to_dst_init_short(cb_raw_w1);
    copy_tile(cb_raw_w1, 0, dst::acc_hi);
    copy_tile(cb_raw_w0, 0, dst::acc_mid);
    copy_tile(cb_raw_d, 0, dst::acc_lo);
}

#ifdef TRISC_MATH
// 今の 32 要素の w1・w0・d を DST から読み，3 本組を r[acc_hi..acc_lo] に作る（定数レジスタ 0 は LREG_RUN の 1.5*2^23）
ALWI void lreg_split_f64(LregDev& w) {
    using namespace sfpi;
    const vUInt w1 = dst_reg[(int)(dst::acc_hi * 32)];
    vInt ex = as<vInt>((w1 << 1) >> 21);                     // E
    ex += vInt(dst_reg[(int)(dst::acc_lo * 32)]);            // E + d
    ex += -896;                                              // hi の指数欄（elsb + 179．elsb = E - 1075 + d）
    const vUInt w0 = dst_reg[(int)(dst::acc_mid * 32)];
    vUInt m = (w1 << 12) >> 9;                               // 仮数の上位 20 bit を FP32 の仮数の位置へ
    m += (w0 >> 29) + 1;                                     // 続く 2 bit と丸め（落とす 30 bit の先頭が 1 なら切り上げ）
    m = (m >> 1) << 1;
    vFloat hi = 0.0f, s = 0.0f;
    v_if (ex > 0) { hi = copysgn(as<vFloat>(as<vUInt>(ex << 23) + m), as<vFloat>(w1)); } v_endif;
    ex += -45;                                               // s の指数欄（elsb + 134）
    v_if (ex > 0) { s = copysgn(as<vFloat>(ex << 23), as<vFloat>(w1)); } v_endif;
    const vFloat c = convert<vFloat>(as<vSMag>((w0 << 25) >> 25), RoundMode::Nearest);   // 下位 7 bit．2^7 未満なので厳密
    const vInt b = as<vInt>(w0 << 2) >> 9;                   // 残り 30 bit（符号つき）の上位 23 bit
    // 1.5*2^23 のビット列に b を足すと，1.5*2^23 + b の FP32 になる（|b| <= 2^22．split_f64 の braw）
    const vFloat fb = as<vFloat>(b + as<vInt>(vFloat(vConstFloatPrgm0))) - vConstFloatPrgm0;
    w.r[dst::acc_hi]  = hi.get();
    w.r[dst::acc_mid] = (fb * s).get();
    w.r[dst::acc_lo]  = (c * s * OZ_TF_LO_SCALE).get();
}

// 整数値 r[d] を ±lim に収める（尾崎 I の桁の上限．lim は正の整数）
ALWI void lreg_clamp(LregDev& w, uint32_t d, float lim) {
    using namespace sfpi;
    vFloat v = w.r[d];
    v_if (sfpi::abs(v) > lim) { v = copysgn(vFloat(lim), v); } v_endif;
    w.r[d] = v.get();
}

// 整数値 |d| <= 127 を符号-絶対値の 8 bit（符号はビット 7）にして DST のタイル t へ整数で書く（SignMag8 + UInt8 への型変換）
ALWI void lreg_store_signmag8(const sfpi::vFloat& d, uint32_t t) {
    using namespace sfpi;
    const vUInt mag = convert<vUInt8>(sfpi::abs(d), RoundMode::NearestEven);
    dst_reg[(int)(t * 32)] = vUInt(mag | ((as<vUInt>(d) >> 31) << 7));
}
// 整数値 |d| <= 2048 を binary16 のビット列にして DST のタイル t へ UInt16 で書く（HalfBits + UInt16 への型変換）
ALWI void lreg_store_half(const sfpi::vFloat& d, uint32_t t) {
    using namespace sfpi;
    vUInt h = as<vUInt>(sfpi::abs(d)) >> 13;                 // (127+e)<<10 | 仮数の上位 10 bit
    v_if (h != 0) { h += (uint32_t)-114688; } v_endif;       // 指数の下駄 127 -> 15（0 は 0 のまま）
    h = h | ((as<vUInt>(d) >> 31) << 15);
    dst_reg[(int)(t * 32)].write(h.get(), SFPSTORE_MOD0_FMT_LO16, SFPSTORE_ADDR_MODE_NOINC);   // 型変換のタイル演算と同じ格納形式
}
#endif

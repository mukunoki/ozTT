// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 再構成の出口の FP64 の組み立てを SFPU で行う手続き（尾崎スキーム I・II 共通）
// ---------------------------------------------------------------------------
// f64_tf.h の assemble_tf_f64（スキーム I）・assemble_frac_f64（スキーム II，1 パス構成の limb 3 本）と同じ値を，32 bit の
// 整数の加減算・シフト・論理演算・23 bit どうしの積だけで求める．条件を外れた要素には印 F64_ASM_REDO を上位語に置き，
// ライタ（RISC-V）が従来の手続きで計算し直す（f64_asm_writer.h）．そのため，ここの条件は狭くてよい．
//
// 演算のラッパ I と DST の読み書き io を引数に取る．デバイスは f64_asm_sfpu.h の SfpuInt・SfpuIo（1 つの値が 32 要素），ホストの
// 検査（tools/tfconv.cpp）は 32 bit の符号なし整数 1 つで，どちらも同じこの手続きを通る．I が持つもの（V は 32 bit の語．
// +・-・|・^ は語ごとの演算）：
//   con(x)                         定数
//   shl<n>(x) shr<n>(x) sar<n>(x)  定数シフト（左・論理右・算術右）
//   shv(x,n) sarv(x,n)             可変シフト（n >= 0 なら左，n < 0 なら右へ -n．|n| <= 31．sarv は右が算術シフト）
//   mlo(a,b) mhi(a,b)              23 bit どうしの積の下位・上位 23 bit（a・b の下位 23 bit だけを見る）
//   lz(x)                          先頭の 0 の数（x != 0）
//   ex(u) man(u)                   FP32 のビット列の指数欄（下駄つき）と，先頭の 1 を補った 24 bit の仮数
//   その場で書き換えるもの：neg_if_neg(c,x)  c < 0 なら x = -x    set_if_neg(c,x,k)  c < 0 なら x = 定数 k
//                           clear_if_zero(c,x,y)  c == 0 なら x = y = 0    add_if_zero(c,x,y)  c == 0 なら x += y
//                           clear_if_nonneg(c,x)  c >= 0 なら x = 0
//                           neg3_if_neg(t,b,c)    t < 0 なら t * 2^60 + b * 2^30 + c の符号を反転する（b・c は 30 bit のまま）
//                           raise_if_small(t,b,c,e)  0 <= t < 2 なら 1 語ぶん繰り上げる（t = t * 2^30 + b，b = c，c = 0，e -= 30）
// io.ld(k)・io.st(k,v) は DST のタイル k の読み書きである．SFPU のレジスタは 8 本しかなく，退避はコンパイラが行わないので，
// 何度も使う limb は要るときに読み直し，途中の値は下の S_* に置く．
//
// 位置合わせ：値を 30 bit ごとの語に分ける．符号つきの仮数 M を 2^s 倍して語に割るとき，下の語は (M << s) の下位 30 bit（0 以上），
//   上の語は M の算術右シフト（床）とすると，上の語 * 2^30 + 下の語 = M * 2^s が厳密に成り立ち，符号の場合分けが要らない．
//   語の和の桁上がりは 30 bit の算術右シフトで上へ送る．
//   スキーム I は上位 limb を基準にした相対的な位置に，スキーム II は絶対的な位置に重ねる．スキーム I の 3 本組は Horner の
//   最後に正規化されていて，中位・下位は上位から約 24・48 bit 下にある．スキーム II の 3 本組は mod 1 で整数部を落とした後の
//   もので，中位・下位は 2^-25・2^-49 の付近に留まり，上位だけが frac の大きさとともに小さくなる（指数の範囲が広い入力では
//   frac が小さい）．上位からの差で受け持つ範囲を決めると，そうした入力でほとんどの要素が計算し直しになる．
#include <cstdint>

constexpr uint32_t F64_ASM_REDO = 0x7FFFFFFFu;   // 計算し直しの印．組み立ての結果の上位語は，指数欄が 2046 以下なのでこの値にならない

namespace f64_asm {

// DST のタイルの割り当て．入力：limb 3 本（壊さない．計算し直しのためにライタへも出す）と指数差分 2 枚．出力：FP64 の 2 語
constexpr uint32_t T_HI = 0, T_MID = 1, T_LO = 2, T_DA = 3, T_DB = 4, T_OUT_LO = 5, T_OUT_HI = 6;
// 途中の値の置き場所（T_DA・T_DB・T_OUT_LO は読み終えた後・書く前に使い回す）
constexpr uint32_t S_A0 = T_DA, S_A1 = T_DB, S_A2 = T_OUT_LO, S_C = T_OUT_LO, S_SGN = T_OUT_HI, S_EB = 7;

// 指数欄 = （入口の手続きが返す e）+ （要素ごとの指数．スキーム II は 2sh を含む）+ exp_base．qw は W = (64 bit の仮数) *
// 2^qw の指数（f64_tf.h）．W を掛ける場合は，積の先頭がビット 127 のときの値
constexpr int32_t exp_base(int32_t qw, bool frac, bool pow2w) { return qw + (frac ? 962 : pow2w ? 960 : 961); }

template <class I> inline __attribute__((always_inline)) typename I::V m30(const typename I::V& x) {
    return I::template shr<2>(I::template shl<2>(x));
}

// 入口の 2 つの手続きは，正規化した絶対値 (a : b)（スキーム II は続く 30 bit の c を S_C に置く）と，絶対値の指数 e を
// 返す．a の最上位ビットは 1，b・c は 30 bit．S_SGN には結果の符号（最上位ビットだけを使う）を，S_EB には，条件を外れた要素だけ
// 負になる値を置く

// スキーム I：3 本の和を，上位 limb の仮数 * 2^37 を基準にした 61 bit の窓に集める（assemble_tf_f64 と同じ窓）．中位は窓に
// 全部入る差（8〜37）だけを，下位は窓の底かそれより下（差 37 以上）だけを受け持つ．下位の窓の下は 0 方向へ切り捨てる
// （acc64_term と同じ．絶対値を右シフトしてから符号を付ける）
template <class I, class Io>
inline __attribute__((always_inline)) void norm_tf(Io& io, typename I::V& a, typename I::V& b, typename I::V& e) {
    using V = typename I::V;
    e = I::ex(io.ld(T_HI));
    V lo, top;
    {
        V M = I::man(io.ld(T_MID));
        I::neg_if_neg(io.ld(T_MID) ^ io.ld(T_HI), M);            // 上位と同符号なら正，異符号なら負
        const V em = I::ex(io.ld(T_MID));
        V s = em - e + 37;                                       // 0..29
        I::clear_if_zero(em, M, s);
        io.st(S_EB, (e - 1) | s | (I::con(29) - s));
        lo = m30<I>(I::shv(M, s));
        top = I::sarv(M, s - 30);
    }
    top = top + I::template shl<7>(I::man(io.ld(T_HI)));
    {
        V M = I::man(io.ld(T_LO));
        const V el = I::ex(io.ld(T_LO));
        V s = el - e + 37;                                       // 0 以下（右へ -s）
        I::clear_if_zero(el, M, s);
        io.st(S_EB, io.ld(S_EB) | (I::con(0) - s));
        I::set_if_neg(s + 31, s, (uint32_t)-31);                 // 31 以上右へ送れば仮数は残らない
        M = I::shv(M, s);
        I::neg_if_neg(io.ld(T_LO) ^ io.ld(T_HI), M);
        lo = lo + M;
    }
    top = top + I::template sar<30>(lo);
    lo = m30<I>(lo);
    io.st(S_EB, io.ld(S_EB) | top | (top - 1));                  // 相殺して 30 bit 以上小さくなったか，負か，桁あふれ
    const V z = I::lz(top);
    e = e - z;
    io.st(S_SGN, io.ld(T_HI));
    b = m30<I>(I::shv(lo, z));
    a = I::shv(top, z) | I::shv(lo, z - 30);
}

// スキーム II の limb t の符号つきの仮数 M と，固定小数（frac * 2^90）の中の語 w（下から 0・1・2）の下端から測った位置 s
// （0 の limb は M = s = 0）
template <class I, class Io>
inline __attribute__((always_inline)) void fixed_term(Io& io, uint32_t t, int32_t w, typename I::V& M, typename I::V& s) {
    M = I::man(io.ld(t));
    I::neg_if_neg(io.ld(t), M);
    const typename I::V e = I::ex(io.ld(t));
    s = e - (60 + 30 * w);
    I::clear_if_zero(e, M, s);
}

// スキーム II：3 本の和を frac * 2^90 の固定小数（30 bit の語 3 つ．いちばん上の語は符号つき 32 bit）に厳密に集める．下位は下端が語 0
// に入るもの（絶対値 2^-67〜2^-37），中位は語 1 に入るもの（2^-37〜2^-7），上位は語 1 か語 2 に入るもの（2^-37 以上）だけを受け持つ．
// どの limb の下端も 2^-90 以上なので，2^-124 より下を切り捨てる従来の手続きでも和は厳密で，同じ値になる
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
        top = I::sarv(M, s - 30) + I::template sar<30>(b);       // 上位の分を足す前に桁上がりを送る（送らないと 32 bit をあふれうる）
        b = m30<I>(b);
    }
    {
        V M, s;
        fixed_term<I>(io, T_HI, 1, M, s);                        // 0..37（|frac| < 1）
        io.st(S_EB, io.ld(S_EB) | s | (I::con(37) - s));
        V t = m30<I>(I::shv(M, s));
        s = s - 30;
        I::clear_if_nonneg(s, t);                                // 下端が語 2 に入るなら，語 1 には何も載らない
        b = b + t;
        top = top + I::sarv(M, s);
    }
    top = top + I::template sar<30>(b);
    b = m30<I>(b);
    // 負なら 3 語まとめて符号を反転する
    io.st(S_SGN, top);
    c = io.ld(S_C);
    I::neg3_if_neg(top, b, c);
    // |frac| < 2^-29 なら 1 語ぶん繰り上げる（それでも小さければ計算し直し．0 もここに入る）
    e = I::con(126);
    I::raise_if_small(top, b, c, e);
    io.st(S_C, c);
    io.st(S_EB, io.ld(S_EB) | (top - 2));                        // 先頭の 0 は 30 個まで（a に 2 語で足りる）
    const V z = I::lz(top);
    e = e - z;
    io.st(S_EB, io.ld(S_EB) | (I::con(123) - e));                // |frac| >= 1/2（±1 の畳み込みが要る）
    const V y = z - 30;
    a = I::shv(top, z) | I::shv(b, y);
    b = m30<I>(I::shv(b, z)) | I::shv(io.ld(S_C), y);
    io.st(S_C, m30<I>(I::shv(io.ld(S_C), z)));
}

// 上位語・下位語に丸めの 1 bit up を足し，符号を付けて置く（下位語の桁上がりが上位語の仮数をあふれさせると，そのまま指数が 1
// 進む）．bad が負なら印
template <class I, class Io>
inline __attribute__((always_inline)) void finish(Io& io, typename I::V& hi, typename I::V& lo, const typename I::V& up,
                                                  const typename I::V& bad) {
    lo = lo + up;
    I::add_if_zero(lo, hi, up);                                  // 和が 0 になるのは，桁上がりしたか，足す前も up も 0 のとき
    io.st(T_OUT_LO, lo);
    hi = hi | I::template shl<31>(I::template shr<31>(io.ld(S_SGN)));
    I::set_if_neg(bad, hi, F64_ASM_REDO);
    io.st(T_OUT_HI, hi);
}

// W が 2 のべき（仮数 2^63 ちょうど）：丸めて詰めるだけ．eb は指数欄で，1..2045 のほかは計算し直し
template <class I, class Io>
inline __attribute__((always_inline)) void pack_pow2(Io& io, const typename I::V& a, const typename I::V& b, typename I::V& eb) {
    using V = typename I::V;
    const V bad = io.ld(S_EB) | (eb - 1) | (I::con(2045) - eb);
    V hi = I::template shr<11>(a) + I::template shl<20>(eb - 1);   // 仮数の先頭の 1 が指数欄を 1 進める
    V lo = I::template shl<21>(a) | I::template shr<9>(b);
    finish<I>(io, hi, lo, I::template shr<31>(I::template shl<23>(b)), bad);
}

// 仮数の上位 64 bit を 23 bit の語 3 つ（上から 18・23・23 bit）に割って S_A2・S_A1・S_A0 に，指数欄を S_EB に置く．
// HAS_C が偽なら 62 bit より下は 0（スキーム I）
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

// A * W（どちらも 64 bit．23 bit の語 3 つずつ）の上位を厳密に求めて丸める．pack_f64 と同じく，切り捨てた積の上位 64 bit の
// ガードビット 1 本で切り上げを決める．最下位の語 a0*w0 の下位 23 bit は桁上がりを生まないので求めない
template <class I, class Io, class W>
inline __attribute__((always_inline)) void pack_mul(Io& io, const W& w0, const W& w1, const W& w2) {
    using V = typename I::V;
    V r3, r4, r5;                                                // 積の上位 59 bit（下から 23・23・13 bit）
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
    // 積の先頭がビット 126（r5 が 12 bit）なら 1 bit 左へ寄せ，指数を 1 下げる．r4 のビット 23 は r5 へ送った分で，下で捨てる
    const V n = I::con(1) - I::template shr<12>(r5);
    {
        const V y = n - 23;
        r5 = I::shv(r5, n) + I::shv(r4, y);
        r4 = I::shv(r4, n) | I::shv(r3, y);
        r3 = I::shv(r3, n);
    }
    V eb = io.ld(S_EB) - n;
    V hi = I::template shl<8>(r5) + I::template shr<24>(I::template shl<9>(r4));   // 仮数の先頭の 1 が指数欄を 1 進める
    V lo = I::template shl<17>(r4) | I::template shr<15>(I::template shl<9>(r3));
    eb = eb - 1;
    hi = hi + I::template shl<20>(eb);
    finish<I>(io, hi, lo, I::template shr<31>(I::template shl<26>(r3)), eb | (I::con(2044) - eb));
}

// 1 要素（デバイスでは 32 要素）の組み立て．limb 3 本と指数差分（shift-e が入っているので，掛け戻す指数は -(dA+dB)）を DST から
// 読み，FP64 の 2 語を T_OUT_LO・T_OUT_HI に置く．W の 23 bit の語 w0..w2 は POW2W なら使わない
template <class I, bool FRAC, bool POW2W, class Io, class W>
inline __attribute__((always_inline)) void assemble(Io& io, int32_t ebase, const W& w0, const W& w1, const W& w2) {
    static_assert(!(FRAC && POW2W), "スキーム II の W は 2 のべきではない");
    {
        typename I::V a, b, e;
        if constexpr (FRAC) norm_frac<I>(io, a, b, e); else norm_tf<I>(io, a, b, e);
        e = e - io.ld(T_DA); e = e - io.ld(T_DB); e = e + ebase;
        if constexpr (POW2W) pack_pow2<I>(io, a, b, e); else store_limbs<I, FRAC>(io, a, b, e);
    }
    if constexpr (!POW2W) pack_mul<I>(io, w0, w1, w2);
}

}  // namespace f64_asm

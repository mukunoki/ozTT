// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// SFPU の演算列を LReg の上でまとめて回すためのラッパ（計算カーネルが sfpu_tf.h の後に取り込む）
// ---------------------------------------------------------------------------
// sfpu_tf.h のラッパ（SfpuDev）は 1 演算ごとにタイル 1 枚を回す：DST から LReg へ読み，1 命令計算し，DST へ書き戻す．
// triple-float の手続きは 10〜80 演算が続くので，時間のほとんどは DST との往復とタイル演算の起動になる．
// ここでは順序を入れ替え，32 要素（SFPU の 1 回の幅）ごとに手続きの全演算を LReg の上で済ませてから次の 32 要素へ移る．
// DST の読み書きは手続きの入口と出口だけになる．
//
// 手続きの写しは持たない：sfpu_tf_proc.h・ozaki2/kernels/recon_crt_proc.h の手続きは演算のラッパの型 W を引数に取るので，
// LregDev を渡すと同じ手続きが LReg 版になる．演算の順と丸めは SfpuDev と同じで，結果もビット単位で同じである
// （違いは下の「SfpuDev と違う所」の 2 点で，どちらも値を変えない）．
//
// 使い方：要素の手続きを W の上で書き，lreg_rows で回す．
//     template <...> ALWI void body(LregDev& w, ...) { w.ld(dst::acc_hi, 0); ...; w.st(dst::acc_hi, 0); }
//     LREG_RUN([&] { lreg_rows([&](LregDev& w) { body(w, ...); }); });
//
// SfpuDev と違う所
//   ・レジスタ r[0..7] は手続きの中の名前で，物理的な LReg ではない．番号が定数なので全部スカラに分解され，物理レジスタは
//     コンパイラが割り当てる（Cpy は消える）．同時に生きている値が LReg の 8 本を超える手続きはコンパイルが止まる
//     （退避する先が無い．黙って誤ることはない）．
//   ・積と加減算を 1 つの SFPMAD にまとめるのは，手続きが SubMul・AddMul（sfpu_tf_proc.h）と書いた所だけである．SFPMAD は
//     積を 27 bit に切って足す（sfpu_tf.h の冒頭）ので，積が FP32 で厳密なときにだけ，分けて計算した場合と同じになる．
//     コンパイラは積の使い道が 1 つの加減算だけだと自動で SFPMAD にまとめるので，Mul・MulS は「+0 を足す SFPMAD」として
//     発行し，まとめられないようにしてある（SFPMUL と同じ命令・同じ値）．まとめると，例えば ModRound の商 fl(d/m) の丸めが
//     消え，偶数の法で d/m がちょうど半整数の要素の剰余が +m/2 と -m/2 のあいだで入れ替わって，結果の最下位ビットが変わる
//     （剰余類は同じなので精度は変わらない．BFP2_b の K=512 の法 80 で起きた）．
//   ・Rnd は x + 1.5*2^23 - 1.5*2^23 で丸める．|x| < 2^22 なら最近接偶数への丸めで，round_tile（_round_even_）と同じ整数に
//     なる（x が負で 0 に丸まるときの 0 の符号だけが違うが，続く演算の値には影響しない）．呼び出しの引数はどれもこの範囲に
//     ある：スライスの値（|x| <= 基数か 2^20），整数部を落とす前の a0（|x| < 2），法での商 |d|/m（|d| <= 2^24，m >= 5）．
//     m <= 4 の法は使えない（ホストの lreg_moduli_ok が確かめる）．
#include "sfpu_tf.h"

#ifdef TRISC_MATH
#include "sfpi.h"

struct LregDev {
    using V = sfpi::impl_::sfpu_t;
    struct SplConst {};                            // 4097（Dekker 分割の定数）は定数レジスタ 2 から読む（下の lreg_radix_const）
    static constexpr SplConst SPL{};
    static constexpr bool FUSE = true;
    V r[8];   // 手続きの中の番号（dst::acc_hi など）で引く

    // スカラ：float の値か float のビット列（SfpuDev の MulS・AddS と同じ 2 通り）
    ALWI static V con(float s) { return sfpi::vFloat(s).get(); }
    template <class T, class = std::enable_if_t<std::is_integral_v<T>>>
    ALWI static V con(T bits) { return sfpi::vFloat(fbf((uint32_t)bits)).get(); }
    ALWI static V con(const sfpi::vFloat& v) { return v.get(); }   // レジスタに載せてある定数（下の lreg_const1・lreg_const2）
    ALWI static V con(SplConst) { return sfpi::vFloat(sfpi::vConstFloatPrgm2).get(); }

    ALWI void Add(uint32_t a, uint32_t b, uint32_t o) { r[o] = (sfpi::vFloat(r[a]) + sfpi::vFloat(r[b])).get(); }
    ALWI void Sub(uint32_t a, uint32_t b, uint32_t o) { r[o] = (sfpi::vFloat(r[a]) - sfpi::vFloat(r[b])).get(); }
    // まとめられない積（上の説明）
    ALWI static V mul(const V& a, const V& b) { return __builtin_rvtt_sfpmad(a, b, sfpi::vFloat(sfpi::vConst0).get(), 0); }
    ALWI void Mul(uint32_t a, uint32_t b, uint32_t o) { r[o] = mul(r[a], r[b]); }
    // 厳密な積の積和（sfpu_tf_proc.h の SubMul・AddMul）
    template <class T> ALWI void SubMul(uint32_t d, uint32_t s, const T& m, uint32_t o) {
        r[o] = (sfpi::vFloat(r[d]) - sfpi::vFloat(r[s]) * sfpi::vFloat(con(m))).get();
    }
    template <class T> ALWI void AddMul(uint32_t a, uint32_t s, const T& c, uint32_t o) {
        r[o] = (sfpi::vFloat(r[a]) + sfpi::vFloat(r[s]) * sfpi::vFloat(con(c))).get();
    }
    ALWI void Cpy(uint32_t s, uint32_t d) { r[d] = r[s]; }
    template <class T> ALWI void MulS(uint32_t d, const T& s) {
        // 2 のべきの定数倍は厳密なので，まとめられても値は変わらない．素の積にすると即値の SFPMULI 1 命令になる
        if (is_pow2_const(s)) r[d] = (sfpi::vFloat(r[d]) * sfpi::vFloat(con(s))).get();
        else                  r[d] = mul(r[d], con(s));
    }
    // コンパイル時に分かる 2 のべきか（float の値か，float のビット列）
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
    ALWI void Ltz(uint32_t d) {                     // r[d] = (r[d] < 0) ? 1 : 0
        sfpi::vFloat o = 0.0f;
        v_if (sfpi::vFloat(r[d]) < 0.0f) { o = 1.0f; } v_endif;
        r[d] = o.get();
    }
    ALWI void FinalFts(uint32_t a, uint32_t b, uint32_t s, uint32_t t, uint32_t w1, uint32_t /*w2*/) {
        sfpu_proc::FastTwoSum(*this, a, b, s, t, w1);
    }
    ALWI void SmallTwoSum() { sfpu_proc::SmallTwoSum(*this); }

    // DST のタイル t の今の 32 要素を r[o] へ／r[o] から
    ALWI void ld(uint32_t o, uint32_t t) { r[o] = sfpi::vFloat(sfpi::dst_reg[(int)(t * 32)]).get(); }
    ALWI void st(uint32_t o, uint32_t t) { sfpi::dst_reg[(int)(t * 32)] = sfpi::vFloat(r[o]); }
};

// 手続きを通して使うスカラ 2 つを SFPU の定数レジスタに載せる（32 要素ごとに即値から作り直さない）．読むのは LREG_C1・LREG_C2
ALWI void lreg_const1(float v) { sfpi::vConstFloatPrgm1 = v; }
ALWI void lreg_const2(float v) { sfpi::vConstFloatPrgm2 = v; }
#define LREG_C1 sfpi::vFloat(sfpi::vConstFloatPrgm1)
#define LREG_C2 sfpi::vFloat(sfpi::vConstFloatPrgm2)

// 基数倍（sfpu_tf.h の tfMulRadix の LReg 版．RDX は基数の float ビット列）．2 のべきでない基数の tfMulR は作業で LReg を
// 8 本とも使うので，基数と 4097 を定数レジスタ 1・2 に置く（LREG_RUN の中，lreg_rows の前に lreg_radix_const を 1 回）
template <uint32_t RDX>
ALWI void lreg_radix_const() {
    if constexpr (!sfpu_proc::radix_is_pow2(RDX)) { lreg_const1(fbf(RDX)); lreg_const2(fbf(SfpuDev::SPL)); }
}
template <uint32_t RDX>
ALWI void lreg_mul_radix(LregDev& w) {
    if constexpr (sfpu_proc::radix_is_pow2(RDX)) sfpu_proc::tfMulP2(w, RDX);
    else                                         sfpu_proc::tfMulR(w, LREG_C1);
}

// タイルの 1 面（32 要素 x 8 回）で body を回す
template <class F>
ALWI void lreg_rows(F&& body) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        LregDev w;
        body(w);
        sfpi::dst_reg++;
    }
}
// タイル 1 枚ぶん（4 面）で fn を回す．定数レジスタ 0 は Rnd の 1.5*2^23（typecast などのタイル演算の init が同じレジスタを
// 使うので，毎回入れ直す）
#define LREG_RUN(fn)                                                                          \
    do {                                                                                      \
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();                               \
        sfpi::vConstFloatPrgm0 = 12582912.0f;                                                 \
        _llk_math_eltwise_unary_sfpu_params_(fn, 0u, VectorMode::RC);                         \
    } while (0)
#else
#define LREG_RUN(fn) do {} while (0)
#endif

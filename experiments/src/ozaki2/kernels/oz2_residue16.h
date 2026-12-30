// SPDX-License-Identifier: Apache-2.0
#pragma once
// 尾崎 II の CRT へ，法へ畳んだ整数 r を UInt16 で運ぶ．
//   |r| は合成後なら floor(m/2)+1 <= 2049，1 桁の法なら floor(m/2)+2 <= 34．
//   B+r（B=0x4b402000 の FP32 値）は ulp が 1 の区間内なので
//   加算は厳密で，下位 16 bit は 0x2000+r．これを UInt16 として格納する．
//   再構成側は同じビット列を Float16_b として展開する．0x17ff..0x2801 はすべて正規数なので
//   元の 16 bit が FP32 の上位にそのまま載り，非正規数のゼロ化や NaN の変換を受けない．
//   復号は 16 bit の非負整数を FP32 へ無誤差で戻して 0x2000 を引く．
#if defined(OZ2_RES16) && defined(TRISC_MATH)
#include "../../common/kernels/sfpu_lreg.h"

namespace oz2_res16 {
constexpr float offset = 8192.f;
ALWI void store(LregDev& w, uint32_t i, uint32_t t) {
    using namespace sfpi;
    const vFloat coded = vFloat(w.r[i]) + (12582912.f + offset);
    dst_reg[(int)(t * 32)].write(coded.get(), SFPSTORE_MOD0_FMT_LO16, SFPSTORE_ADDR_MODE_NOINC);
}
ALWI void decode(LregDev& w, uint32_t i) {
    using namespace sfpi;
    const vUInt bits = as<vUInt>(vFloat(w.r[i]));
    w.r[i] = (convert<vFloat>(as<vSMag>(bits >> 16), RoundMode::Nearest) - offset).get();
}
}  // namespace oz2_res16
#endif

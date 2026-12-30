// SPDX-License-Identifier: Apache-2.0
// Compact residue encoding shared between the GEMM and reconstruction stages.
#pragma once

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
}
#endif

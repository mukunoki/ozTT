// SPDX-License-Identifier: Apache-2.0
// Split FP64 operands in SFPU local registers using the per-row or per-column scale.
#pragma once

#include "sfpu_lreg.h"
#include "slice_f64_args.h"
#include "api/compute/pack.h"

constexpr auto cb_raw_w1 = tt::CBIndex(slice_f64_args::CB_HI);
constexpr auto cb_raw_w0 = tt::CBIndex(slice_f64_args::CB_BRAW);
constexpr auto cb_raw_d  = tt::CBIndex(slice_f64_args::CB_SCALE);

ALWI void raw_wait_input() { cb_wait_front(cb_raw_w1, 1); cb_wait_front(cb_raw_w0, 1); cb_wait_front(cb_raw_d, 1); }
ALWI void raw_pop_input()  { cb_pop_front(cb_raw_w1, 1);  cb_pop_front(cb_raw_w0, 1);  cb_pop_front(cb_raw_d, 1); }

ALWI void raw_copy_input() {
    copy_tile_to_dst_init_short(cb_raw_w1);
    copy_tile(cb_raw_w1, 0, dst::acc_hi);
    copy_tile(cb_raw_w0, 0, dst::acc_mid);
    copy_tile(cb_raw_d, 0, dst::acc_lo);
}

#ifdef TRISC_MATH

ALWI void lreg_split_f64(LregDev& w) {
    using namespace sfpi;
    const vUInt w1 = dst_reg[(int)(dst::acc_hi * 32)];
    vInt ex = as<vInt>((w1 << 1) >> 21);
    ex += vInt(dst_reg[(int)(dst::acc_lo * 32)]);
    ex += -896;
    const vUInt w0 = dst_reg[(int)(dst::acc_mid * 32)];
    vUInt m = (w1 << 12) >> 9;
    m += (w0 >> 29) + 1;
    m = (m >> 1) << 1;
    vFloat hi = 0.0f, s = 0.0f;
    v_if (ex > 0) { hi = copysgn(as<vFloat>(as<vUInt>(ex << 23) + m), as<vFloat>(w1)); } v_endif;
    ex += -45;
    v_if (ex > 0) { s = copysgn(as<vFloat>(ex << 23), as<vFloat>(w1)); } v_endif;
    const vFloat c = convert<vFloat>(as<vSMag>((w0 << 25) >> 25), RoundMode::Nearest);
    const vInt b = as<vInt>(w0 << 2) >> 9;

    const vFloat fb = as<vFloat>(b + as<vInt>(vFloat(vConstFloatPrgm0))) - vConstFloatPrgm0;
    w.r[dst::acc_hi]  = hi.get();
    w.r[dst::acc_mid] = (fb * s).get();
    w.r[dst::acc_lo]  = (c * s * OZ_TF_LO_SCALE).get();
}

ALWI void lreg_clamp(LregDev& w, uint32_t d, float lim) {
    using namespace sfpi;
    vFloat v = w.r[d];
    v_if (sfpi::abs(v) > lim) { v = copysgn(vFloat(lim), v); } v_endif;
    w.r[d] = v.get();
}

ALWI void lreg_store_signmag8(const sfpi::vFloat& d, uint32_t t) {
    using namespace sfpi;
    const vUInt mag = convert<vUInt8>(sfpi::abs(d), RoundMode::NearestEven);
    dst_reg[(int)(t * 32)] = vUInt(mag | ((as<vUInt>(d) >> 31) << 7));
}

ALWI void lreg_store_half(const sfpi::vFloat& d, uint32_t t) {
    using namespace sfpi;
    vUInt h = as<vUInt>(sfpi::abs(d)) >> 13;
    v_if (h != 0) { h += (uint32_t)-114688; } v_endif;
    h = h | ((as<vUInt>(d) >> 31) << 15);
    dst_reg[(int)(t * 32)].write(h.get(), SFPSTORE_MOD0_FMT_LO16, SFPSTORE_ADDR_MODE_NOINC);
}
#endif

// SPDX-License-Identifier: Apache-2.0
// modslice_digit.cpp
#include "digits.h"
#include "slice_lreg.h"
#include "sparse_fix.h"
#include "api/compute/eltwise_unary/typecast.h"

using namespace oz2_args;
constexpr auto cb_out = tt::CBIndex(CB_PLANE_OUT);

constexpr uint32_t S = get_compile_time_arg_val(SC_S);
// SC_NRDIG = upper bound on the number of digits a residue is split into. 2 selects (A)(B)(C)(E)(F) above
// (BFP4 additionally uses the 3 digits of (D) at run time), 5 selects (D), balanced n digits (n is at
// most 5 and is set per modulus).
constexpr uint32_t NRDIG = get_compile_time_arg_val(SC_NRDIG);
// 1 outputs the digits as IEEE binary16 bit patterns (UInt16) (FP16 path. HalfBits in sfpu_tf.h).
// This works around the values being corrupted when packing directly from the FP32 DST to Float16.
constexpr uint32_t OUT_HALF = get_compile_time_arg_val(SC_OUT_HALF);
constexpr uint32_t DF_F32   = (uint32_t)DataFormat::Float32;
constexpr uint32_t DF_U16   = (uint32_t)DataFormat::UInt16;
// The balanced-n-digit branch (method (D), below) does not convert the digits to binary16 (it continues
// without passing through HalfBits). The FP16 path (digit bound 32) does not use balanced n digits
// (oz2_split_mode on the host does not assign BAL to the paths with digit bound 15 or more). XMODE=3 can
// still occur at run time with NRDIG=2 (the balanced 3 digits of BFP4), so the static_assert below
// only forbids the combination with the 5-digit configuration; that the FP16 path has no BAL modulus is
// checked by the host (build_slice in stages.hpp).
static_assert(!OUT_HALF || NRDIG <= 2, "the binary16 output is used only on the 2-digit splitting path");
constexpr uint32_t MAXS = OZ2_MAXS;   // digit_limits.h
static_assert(S <= MAXS, "the number of moduli exceeds the size of the fixed arrays");
// Numbers of the digit-making modes (Oz2XMode in digit_limits.h). When a number is added, add the branch
// below and then update this assertion (otherwise a modulus with the new number silently falls into the
// default branch (2 digits by rounding to nearest)).
static_assert(OZ2_XMODE_COUNT == 5, "a digit-making mode was added: add the branch in kernel_main");
// The upper bound on the number of digits is 2 ((A)(B)(C)(E)(F); BFP4 additionally the 3 digits of (D))
// or 5 ((D). BFP2).
static_assert(NRDIG == 2 || NRDIG == 5, "NRDIG must be 2 ((A)(B)(C)(E)(F), 3-digit (D)) or 5 ((D), BFP2)");

#ifdef TRISC_MATH

ALWI void lreg_put(const LregDev& w, uint32_t r, uint32_t t) {
    if constexpr (OUT_HALF) lreg_store_half(sfpi::vFloat(w.r[r]), t);
    else                    sfpi::dst_reg[(int)(t * 32)] = sfpi::vFloat(w.r[r]);
}
inline void lreg_digits(uint32_t mode, float m, float rinv, const float* c, float q, float qinv, uint32_t nd, uint32_t off) {
    const uint32_t t0 = oz2_plane_tile(off), t1 = oz2_plane_tile(off + 1), t2 = oz2_plane_tile(off + 2);
    if constexpr (OUT_HALF == 0) {
        if (mode == OZ2_XMODE_BAL) {
            lreg_modulus(m, rinv, c, [&](LregDev& w) {
                for (uint32_t j = 0; j + 1 < nd; j++) {
                    oz2_proc::split_bal_step(w, 5, q, qinv);
                    lreg_put(w, 5, oz2_plane_tile(off + j));
                }
                lreg_put(w, 2, oz2_plane_tile(off + nd - 1));
            });
            return;
        }
    }
    if constexpr (NRDIG == 2) {
        if (mode == OZ2_XMODE_ONE) {
            lreg_modulus(m, rinv, c, [&](LregDev& w) { lreg_put(w, 2, t0); });
        } else if (mode == OZ2_XMODE_KAR) {
            lreg_modulus(m, rinv, c, [&](LregDev& w) {
                oz2_proc::split_kar(w, q, qinv);
                lreg_put(w, 5, t0); lreg_put(w, 6, t1); lreg_put(w, 7, t2);
            });
        } else if (mode == OZ2_XMODE_SQS) {
            lreg_modulus(m, rinv, c, [&](LregDev& w) {
                oz2_proc::split_round(w, q, qinv);
                sfpi::vFloat l = w.r[5], h = w.r[6];
                oz2_sqs_fix(l, h, sfpi::vFloat(q));
                w.r[5] = l.get(); w.r[6] = h.get();
                lreg_put(w, 5, t0); lreg_put(w, 6, t1);
            });
        } else {
            lreg_modulus(m, rinv, c, [&](LregDev& w) {
                oz2_proc::split_round(w, q, qinv);
                lreg_put(w, 5, t0); lreg_put(w, 6, t1);
            });
        }
    }
}
#endif
// Runtime arguments (S values each, in the order of the moduli. The layout is sl_* in args.h):
//   ntiles, MOD, RINV = 1/m, the constants 2^(20k) mod m (k = 1..NDIGIT-1), which are the weights of the
//   radix-2^20 digits of A' reduced modulo m, followed by Q (radix of the digit splitting), QINV = 1/q,
//   XMODE (how the digits are made: Oz2XMode in digit_limits.h. RND = 2 digits by rounding to nearest
//   (square, WIDE), KAR = Karatsuba with rounding up (radix q), SQS = (E) square with sparse digits,
//   BAL = (D) balanced n digits, ONE = (F) one digit), NDIG (number of digits n of (D). 0 otherwise)

void kernel_main() {
    uint32_t ntiles = get_arg_val<uint32_t>(sl_ntiles());
    float MOD[MAXS], RINV[MAXS], C[MAXS][OZ2_NDIGIT - 1], Q[MAXS], QINV[MAXS], XMODE[MAXS];
    constexpr uint32_t A_MOD = sl_mod(S, 0), A_RINV = sl_rinv(S, 0);
    for (uint32_t i = 0; i < S; i++) { MOD[i] = fbf(get_arg_val<uint32_t>(A_MOD + i));
                                       RINV[i] = fbf(get_arg_val<uint32_t>(A_RINV + i)); }
    constexpr uint32_t A_W = sl_weight(S, 0, 0);   // first digit weight. Modulus i of digit j: A_W + j*S + i
    for (uint32_t i = 0; i < S; i++)
        for (uint32_t j = 0; j + 1 < OZ2_NDIGIT; j++)
            C[i][j] = fbf(get_arg_val<uint32_t>(A_W + j * S + i));
    constexpr uint32_t A_Q = sl_q(S, OZ2_NDIGIT, 0), A_QINV = sl_qinv(S, OZ2_NDIGIT, 0),
                       A_XMODE = sl_xmode(S, OZ2_NDIGIT, 0), A_NDIG = sl_ndig(S, OZ2_NDIGIT, 0);
    for (uint32_t i = 0; i < S; i++) { Q[i] = fbf(get_arg_val<uint32_t>(A_Q + i));
                                       QINV[i] = fbf(get_arg_val<uint32_t>(A_QINV + i)); }
    uint32_t NDIG[MAXS];
    for (uint32_t i = 0; i < S; i++) XMODE[i] = fbf(get_arg_val<uint32_t>(A_XMODE + i));
    for (uint32_t i = 0; i < S; i++) NDIG[i] = get_arg_val<uint32_t>(A_NDIG + i);
#if OZ_LREG

    uint32_t np[MAXS], MODE[MAXS];
    for (uint32_t i = 0; i < S; i++) {
        MODE[i] = (uint32_t)XMODE[i];
        np[i] = MODE[i] == OZ2_XMODE_KAR ? 3u : MODE[i] == OZ2_XMODE_BAL ? NDIG[i] : MODE[i] == OZ2_XMODE_ONE ? 1u : 2u;
    }
    oz2_slice_lreg(ntiles, S, np, cb_out, [&](uint32_t i, uint32_t off) {
        MATH((lreg_digits(MODE[i], MOD[i], RINV[i], C[i], Q[i], QINV[i], NDIG[i], off)));
    });
    return;
#endif
    for (uint32_t ti = 0; ti < ntiles; ti++) {
        // Make the digits of A' from one operand tile (normalization, integer conversion, digit splitting)
        oz2_make_digits();
        for (uint32_t i = 0; i < S; i++) {
            tile_regs_acquire();
            init_sfpu(cb_dlo, cb_out);
            const float q = Q[i], qinv = QINV[i];
            SfpuDev w;
            // reg2 = A' mod m (a signed representative, |r| <= floor(m/2)+1; digits.h). Up to here the
            // processing is shared with the INT8 path.
            oz2_residue(MOD[i], RINV[i], C[i]);
            // Splitting into digits. The point is to split the signed residue as it is, without
            // bringing it back to [0,m); this halves the bound on the digit magnitudes, so that the
            // digits fit in the exact integers of FP8.
            const bool kar = XMODE[i] == (float)OZ2_XMODE_KAR, sqs = XMODE[i] == (float)OZ2_XMODE_SQS,
                       bal = XMODE[i] == (float)OZ2_XMODE_BAL, one = XMODE[i] == (float)OZ2_XMODE_ONE;
            if (bal) {
                // Method (D): balanced n digits (n = NDIG[i], 1..5). All n planes are made within one
                // acquire (the contents of DST do not survive once it is released).
                // reg2 is cur (the residue at first), reg6 the quotient, reg7 scratch. As for the digit
                // locations OUT, the lower n-1 digits use registers that do not overlap these, and the
                // top digit is the cur (reg2) that remains at the end (for n=1 the residue itself is
                // the digit).
                constexpr uint32_t OUT[4] = {0, 1, 3, 5};
                const uint32_t nd = NDIG[i];
                for (uint32_t j = 0; j + 1 < nd; j++) {
                    oz2_proc::split_bal_step(w, OUT[j], q, qinv);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                for (uint32_t j = 0; j < nd; j++) {
                    cb_reserve_back(cb_out, 1); pack_tile(j + 1 < nd ? OUT[j] : 2u, cb_out); cb_push_back(cb_out, 1);
                }
                tile_regs_release();
                continue;                                    // skips the 2-digit processing below
            }
            if (one) {
                // Method (F): one digit. The residue itself (|r| <= 32. The moduli m <= 65 of the AWE
                // path with digit bound 32) becomes a single digit matrix.
                Cpy(2,5);
            } else if (!kar) {

                oz2_proc::split_round(w, q, qinv);
                // Method (E): move the digits into the exact integers of e4m3 (|x| <= 16, or even and
                // at most 32)
                if (sqs) Oz2SqsFix(5, 6, q);
            } else {

                oz2_proc::split_kar(w, q, qinv);
            }
            if constexpr (OUT_HALF) {
                // FP16 path: the digits (reg5 = lo, reg6 = hi, and reg7 = s for Karatsuba) are turned
                // into integer values equal to their binary16 bit patterns and are then typecast to
                // UInt16. reg0..4 are no longer used at this point, so reg0,1,3 are passed to HalfBits
                // as scratch. The digits are at most +-32, inside the HalfBits contract |d| <= 2048.
                HalfBits(5, 0, 1, 3);
                if (!one) HalfBits(6, 0, 1, 3);
                if (kar) HalfBits(7, 0, 1, 3);
                typecast_tile_init<DF_F32, DF_U16>();
                typecast_tile<DF_F32, DF_U16>(5);
                if (!one) typecast_tile<DF_F32, DF_U16>(6);
                if (kar) typecast_tile<DF_F32, DF_U16>(7);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            // Reserve and push one tile at a time. Moduli with 2 planes and with 3 planes are mixed, so
            // reserving the planes of a modulus together would not divide the ring length of the CB
            // (16), and a write that crosses the boundary would be corrupted (the same reason why
            // recon_crt takes a depth that is a multiple of the number of limbs).
            auto emit = [&](uint32_t r) {
                cb_reserve_back(cb_out, 1); pack_tile(r, cb_out); cb_push_back(cb_out, 1);
            };
            emit(5);                 // lo digit (the residue itself in the one-digit method)
            if (!one) emit(6);       // hi digit
            if (kar) emit(7);        // sum digit (third matrix of Karatsuba)
            tile_regs_release();
        }
        oz2_digits_pop();
    }
}

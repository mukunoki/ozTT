// SPDX-License-Identifier: Apache-2.0
// modslice_int8.cpp
#include "digits.h"
#include "slice_lreg.h"
#include "api/compute/eltwise_unary/typecast.h"

using namespace oz2_args;
constexpr auto cb_out = tt::CBIndex(CB_PLANE_OUT);  // output: the S residues

constexpr uint32_t S = get_compile_time_arg_val(SC_S);   // number of moduli (the host decides it from K)
// Upper bound on the number of moduli (for the static allocation of the arrays. digit_limits.h)
constexpr uint32_t MAXS = OZ2_MAXS;
static_assert(S <= MAXS, "the number of moduli exceeds the size of the fixed arrays");
// The per-modulus MOD[i], the reciprocal RINV[i] and the digit weights C0/C1 (/C2/C3) are all passed as
// runtime arguments (float bit patterns). This lets the host alone replace both the precision b and
// the set of moduli. The layout is sl_* in args.h: ntiles, MOD, RINV,
// C0, C1 (C2 = 2^60 mod m only with 4 or more digits (b > 60), C3 = 2^80 mod m only with 5 digits (b > 80))
constexpr uint32_t DF_F32 = (uint32_t)DataFormat::Float32;
constexpr uint32_t DF_U8  = (uint32_t)DataFormat::UInt8;

void kernel_main() {
    uint32_t ntiles = get_arg_val<uint32_t>(sl_ntiles());
    float MOD[MAXS], RINV[MAXS], C[MAXS][OZ2_NDIGIT - 1];
    // Read the modulus-related constants from the runtime arguments (all computed by the host)
    constexpr uint32_t A_MOD = sl_mod(S, 0), A_RINV = sl_rinv(S, 0);
    for (uint32_t i = 0; i < S; i++) { MOD[i] = fbf(get_arg_val<uint32_t>(A_MOD + i));
                                       RINV[i] = fbf(get_arg_val<uint32_t>(A_RINV + i)); }
    // C[i][j] = 2^((j+1)*20) mod m_i (digit weights). 4 digits use up to the third, 5 digits up to the
    // fourth.
    constexpr uint32_t A_W = sl_weight(S, 0, 0);   // first digit weight. Modulus i of digit j: A_W + j*S + i
    for (uint32_t i = 0; i < S; i++)
        for (uint32_t j = 0; j + 1 < OZ2_NDIGIT; j++)
            C[i][j] = fbf(get_arg_val<uint32_t>(A_W + j * S + i));
#if OZ_LREG

    uint32_t np[MAXS];
    for (uint32_t i = 0; i < S; i++) np[i] = 1;
    oz2_slice_lreg(ntiles, S, np, cb_out, [&](uint32_t i, uint32_t off) {
        MATH((lreg_modulus(MOD[i], RINV[i], C[i], [&](LregDev& w) {
            lreg_store_signmag8(sfpi::vFloat(w.r[2]), oz2_plane_tile(off));
        })));
    });
    return;
#endif
    for (uint32_t ti = 0; ti < ntiles; ti++) {
        // Make the digits of A' from one operand tile (normalization, integer conversion, digit splitting)
        oz2_make_digits();
        for (uint32_t i = 0; i < S; i++) {   // one output tile per modulus
            tile_regs_acquire();
            init_sfpu(cb_dlo, cb_out);
            // reg2 = A' mod m (the symmetric residue, |r| <= floor(m/2) <= 127: for m <= 255 the sum
            // in oz2_residue stays below 2^22; digits.h). Up to here the processing is shared with
            // the digit-splitting path.
            oz2_residue(MOD[i], RINV[i], C[i]);
            SignMag8(2, 3, 4);                   // encode as sign-magnitude (sfpu_tf.h)
            typecast_tile_init<DF_F32, DF_U8>(); typecast_tile<DF_F32, DF_U8>(2);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_reconfig_data_format(cb_out);
            pack_tile(2, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        oz2_digits_pop();
    }
}

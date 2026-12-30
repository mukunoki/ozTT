// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 尾崎スキーム I：再構成の計算カーネル 2 本（recon_tf_f32in.cpp・recon_tf_i32in.cpp）が共有する出口
// ---------------------------------------------------------------------------
// Horner で畳んだアキュムレータの 3 本組（DST の dst::acc_hi・acc_mid・acc_lo）を，ライタ recon_f64_writer.cpp が
// 読む 3 つの CB へ出す．CB の番号は hi・lo・mid の順（oz1_args.h の冒頭）で DST の並びと違うので，取り違えないよう
// 出し方をここの 1 か所に置く（片方だけ直すと，入力の形式によって limb の並びが黙って食い違うため）．

#include "api/compute/pack.h"
#include "../../common/kernels/sfpu_tf_proc.h"   // DST の名前（namespace dst）
#include "oz1_args.h"

template <class Extra>
ALWI void recon_pack_triple(Extra extra) {
    constexpr auto cb_hi  = tt::CBIndex(oz1_args::CB_LIMB_HI);
    constexpr auto cb_lo  = tt::CBIndex(oz1_args::CB_LIMB_LO);
    constexpr auto cb_mid = tt::CBIndex(oz1_args::CB_LIMB_MID);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_hi, 1);
    cb_reserve_back(cb_mid, 1);
    cb_reserve_back(cb_lo, 1);
    pack_reconfig_data_format(cb_hi);  pack_tile(dst::acc_hi, cb_hi);
    pack_reconfig_data_format(cb_mid); pack_tile(dst::acc_mid, cb_mid);
    pack_reconfig_data_format(cb_lo);  pack_tile(dst::acc_lo, cb_lo);
    cb_push_back(cb_hi, 1);
    cb_push_back(cb_mid, 1);
    cb_push_back(cb_lo, 1);
    extra();                     // 同じ DST からほかに出すもの（recon_emit）
    tile_regs_release();
}
ALWI void recon_pack_triple() { recon_pack_triple([] {}); }

#if defined(OZ_LREG) && OZ_LREG
#include "../../common/kernels/f64_asm_sfpu.h"
// FP64 の組み立ての定数（SFPU で組み立てない構成では使わない）
ALWI F64AsmConst recon_asm_const() {
    using namespace oz1_args;
    return f64_asm_const((int32_t)get_arg_val<uint32_t>(RCR_EBASE), get_arg_val<uint32_t>(RCR_WHI), get_arg_val<uint32_t>(RCR_WLO));
}
// Horner の後の出口．ASM は oz1_args.h の RC_ASM（0 なら 3 本組だけを出し，ライタが組み立てるか limb のまま書く）
template <uint32_t ASM>
ALWI void recon_emit(const F64AsmConst& k) {
    if constexpr (ASM == 0) { recon_pack_triple(); return; }
    else {
        f64_asm_tile<false, ASM == 2>(k);
        recon_pack_triple([] { f64_asm_pack(); });
    }
}
#endif

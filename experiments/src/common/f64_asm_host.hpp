// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// 再構成の出口の FP64 の組み立てを SFPU で行う構成の CB（尾崎スキーム I・II 共通．ホスト側）
// 役割の分担は common/kernels/f64_asm_sfpu.h（計算カーネル）と f64_asm_writer.h（ライタ）の冒頭にある．
#include "common/ozaki_gemm_host.hpp"
#include "common/kernels/f64_tf.h"         // OZ_F64_TILE_BYTES
#include "common/kernels/f64_asm_args.h"
#include "common/kernels/f64_asm_proc.h"   // 指数の定数 exp_base

// cb_f64 はライタの作業領域（並べ替えた FP64 のタイル．書き出しと次の並べ替えを重ねるので 2 枚）．in_fmt は再構成の入力の CB の
// 形式で，指数差分の CB も同じにする：32 bit の語をそのまま DST へ運ぶだけなので形式はどれでもよく，同じなら展開の設定を
// 切り替えなくて済む
static inline void make_f64_asm_cbs(tt::tt_metal::Program& program, const tt::tt_metal::CoreRange& cores, uint32_t cb_f64,
                                    tt::DataFormat in_fmt) {
    namespace fa = f64_asm_args;
    const uint32_t word_tile = tt::tile_size(tt::DataFormat::Float32);
    make_cb(program, cores, (tt::CBIndex)cb_f64, tt::DataFormat::Float32, 2, OZ_F64_TILE_BYTES);
    make_cb(program, cores, (tt::CBIndex)fa::CB_ASM_DLT, in_fmt, 2 * fa::ASM_DEPTH, word_tile);
    make_cb(program, cores, (tt::CBIndex)fa::CB_ASM_OUT, tt::DataFormat::Float32, 2 * fa::ASM_DEPTH, word_tile);
}

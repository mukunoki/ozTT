// SPDX-License-Identifier: Apache-2.0
// Double-buffer the raw output and transport exponent deltas as 32-bit words.
#pragma once
#include "common/gemm_host.hpp"
#include "common/kernels/f64_tf.h"
#include "common/kernels/f64_asm_args.h"
#include "common/kernels/f64_asm_proc.h"
namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {
static inline void make_f64_asm_cbs(tt::tt_metal::Program& program, const tt::tt_metal::CoreRange& cores,
                                    uint32_t cb_f64, tt::DataFormat in_fmt) {
    namespace fa = f64_asm_args;
    const uint32_t word_tile = tt::tile_size(tt::DataFormat::Float32);
    make_cb(program, cores, (tt::CBIndex)cb_f64, tt::DataFormat::Float32, 2, OZ_F64_TILE_BYTES);
    make_cb(program, cores, (tt::CBIndex)fa::CB_ASM_DLT, in_fmt, 2 * fa::ASM_DEPTH, word_tile);
    make_cb(program, cores, (tt::CBIndex)fa::CB_ASM_OUT, tt::DataFormat::Float32, 2 * fa::ASM_DEPTH, word_tile);
}
}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS

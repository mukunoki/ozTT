// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host-side argument builders of the FP64 reader of the slicing stage
// (common/kernels/slice_f64_reader.cpp), shared by both Ozaki schemes.
//
// With raw enabled the SFPU reads both 32-bit words of each FP64 input.
// Otherwise the reader applies the scale and passes triple-float limbs.
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <cstdint>
#include <vector>
#include "common/kernels/slice_f64_args.h"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// Compile-time arguments: the TensorAccessorArgs of the FP64 operand and of the exponent deltas, followed
// by ReaderCT (CT_SF selects the soft-float variant of the kernel, a diagnostic that the library never
// uses). CT_RAW selects the register-local split.
inline std::vector<uint32_t> f64_reader_ct(const tt::tt_metal::distributed::MeshBuffer& f64,
                                           const tt::tt_metal::distributed::MeshBuffer& dlt, bool raw) {
    namespace sa = slice_f64_args;
    std::vector<uint32_t> ct;
    tt::tt_metal::TensorAccessorArgs(f64).append_to(ct);
    tt::tt_metal::TensorAccessorArgs(dlt).append_to(ct);
    const size_t o = ct.size();
    ct.resize(o + sa::CT_COUNT);
    ct[o + sa::CT_SF] = 0u;
    ct[o + sa::CT_SPLIT] = 0u;
    ct[o + sa::CT_RAW] = raw;
    static_assert(sa::CT_COUNT == 3, "fill the new ReaderCT entry here");
    return ct;
}

// Runtime arguments (ReaderRT) of one core: num input tiles starting at tile start. mode 0 = A (the index
// of the exponent delta is the tile index / dlt_stride), mode 1 = B (the tile index % dlt_stride).
inline std::vector<uint32_t> f64_reader_rt(uint32_t f64_addr, uint32_t dlt_addr, uint32_t num, uint32_t start,
                                           uint32_t dlt_stride, uint32_t mode) {
    namespace sa = slice_f64_args;
    std::vector<uint32_t> rt(sa::R_COUNT);
    rt[sa::R_F64_ADDR] = f64_addr;
    rt[sa::R_DLT_ADDR] = dlt_addr;
    rt[sa::R_NUM] = num;
    rt[sa::R_START] = start;
    rt[sa::R_DLT_STRIDE] = dlt_stride;
    rt[sa::R_MODE] = mode;
    static_assert(sa::R_COUNT == 6, "fill the new ReaderRT entry here");
    return rt;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS
